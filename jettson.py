"""Export the traffic RNN on a host, then run NumPy-only inference on a Jetson.

Host:
    python jettson.py --export --model rnn.keras --data Metro_Interstate_Traffic_Volume.csv

Jetson:
    python3 jettson.py --weights jetson_rnn.npz
    python3 jettson.py --weights jetson_rnn.npz --input latest_168_hours.csv --runs 300
"""

import argparse
import csv
import json
import os
import platform
import time

import numpy as np


WINDOW = 168

# preparing the CSV file for uploading to the Jetson. 
# Ensuring the data is readable for a prediction window with no errors. 
def _clean_traffic_series(csv_path):

    """Reproduce the project's timestamp-gap filling for traffic_volume."""
    import pandas as pd

    frame = pd.read_csv(csv_path, usecols=["date_time", "traffic_volume"])
    frame["date_time"] = pd.to_datetime(frame["date_time"])
    frame = frame.set_index("date_time").sort_index()
    frame = frame[~frame.index.duplicated(keep="first")]

    differences = frame.index.to_series().diff()
    positions = [
        i for i, delta in enumerate(differences)
        if pd.notna(delta) and delta in (pd.Timedelta(hours=2), pd.Timedelta(hours=3))
    ]
    inserted_rows = []
    inserted_timestamps = []
    for i in positions:
        missing_hours = int(differences.iloc[i].total_seconds() // 3600 - 1)
        previous_row = frame.iloc[i - 1].copy()
        previous_timestamp = frame.index[i - 1]
        for hour_offset in range(1, missing_hours + 1):
            inserted_rows.append(previous_row.copy())
            inserted_timestamps.append(previous_timestamp + pd.Timedelta(hours=hour_offset))

    if inserted_rows:
        copied_rows = pd.DataFrame(inserted_rows, index=inserted_timestamps)
        frame = pd.concat([frame, copied_rows]).sort_index()

    def remaining_gap_timestamps(dataframe):
        sorted_data = dataframe.sort_index()
        deltas = sorted_data.index.to_series().diff()
        gap_positions = [
            i for i, delta in enumerate(deltas)
            if pd.notna(delta) and delta > pd.Timedelta(hours=1)
        ]
        timestamps = []
        for i in gap_positions:
            missing_hours = int(deltas.iloc[i].total_seconds() // 3600 - 1)
            start = sorted_data.index[i - 1]
            timestamps.extend(
                start + pd.Timedelta(hours=offset)
                for offset in range(1, missing_hours + 1)
            )
        return sorted_data, timestamps

    def fill_from_offset(dataframe, timestamps, offset):
        source_rows = []
        source_timestamps = []
        for timestamp in timestamps:
            source_timestamp = timestamp - offset
            if source_timestamp in dataframe.index:
                row = dataframe.loc[source_timestamp]
                if isinstance(row, pd.DataFrame):
                    raise ValueError(f"Duplicate source timestamp: {source_timestamp}")
                source_rows.append(row.copy())
                source_timestamps.append(timestamp)
        if source_rows:
            copied_rows = pd.DataFrame(source_rows, index=source_timestamps)
            dataframe = pd.concat([dataframe, copied_rows]).sort_index()
        return dataframe

    for offset in (
        pd.Timedelta(days=7),
        pd.Timedelta(days=14),
        pd.DateOffset(years=1),
    ):
        frame, gaps = remaining_gap_timestamps(frame)
        frame = fill_from_offset(frame, gaps, offset)

    values = frame["traffic_volume"].to_numpy(dtype=np.float64)
    if not len(values):
        raise ValueError("The traffic CSV contains no observations.")
    if not np.isfinite(values).all():
        raise ValueError("The cleaned traffic series contains missing or non-finite values.")
    return frame.index, values

#Export model function to take the trained rnn model and export as a .npz
#file with the weights from the rnn model file.
def export_model(model_path, csv_path, output_path):
    import io
    import zipfile

    import h5py
    import tensorflow as tf

    timestamps, traffic = _clean_traffic_series(csv_path)
    if len(traffic) <= WINDOW:
        raise ValueError(f"At least {WINDOW + 1} cleaned observations are required.")

    train_size = int(len(traffic) * 0.60)
    train = traffic[:train_size]
    mean = float(train.mean())
    scale = float(train.std())
    if scale == 0:
        scale = 1.0
    standardized = ((traffic - mean) / scale).astype(np.float32)

    with zipfile.ZipFile(model_path) as model_archive:
        model_config = json.loads(model_archive.read("config.json"))
        weights_file = model_archive.read("model.weights.h5")
    layers = model_config["config"]["layers"]
    layer_types = [layer["class_name"] for layer in layers]
    rnn_config = next((layer["config"] for layer in layers if layer["class_name"] == "SimpleRNN"), {})
    dense_config = next((layer["config"] for layer in layers if layer["class_name"] == "Dense"), {})
    if (
        layer_types != ["InputLayer", "SimpleRNN", "Dense"]
        or rnn_config.get("activation") != "tanh"
        or rnn_config.get("units") != 64
        or rnn_config.get("return_sequences") is not False
        or rnn_config.get("use_bias") is not True
        or dense_config.get("activation") != "linear"
        or dense_config.get("units") != 1
        or dense_config.get("use_bias") is not True
    ):
        raise ValueError("This exporter supports one tanh SimpleRNN followed by one linear Dense layer.")

    with h5py.File(io.BytesIO(weights_file), "r") as weight_archive:
        rnn_weights = [
            weight_archive[f"layers/simple_rnn/cell/vars/{index}"][()]
            for index in range(3)
        ]
        dense_weights = [
            weight_archive[f"layers/dense/vars/{index}"][()]
            for index in range(2)
        ]
    reference_model = tf.keras.Sequential([
        tf.keras.Input(shape=(WINDOW, 1)),
        tf.keras.layers.SimpleRNN(64, activation="tanh", use_bias=True),
        tf.keras.layers.Dense(1, activation="linear", use_bias=True),
    ])
    reference_model.set_weights(rnn_weights + dense_weights)

    check_count = min(128, len(standardized) - WINDOW)
    check_starts = np.arange(len(standardized) - check_count - WINDOW + 1, len(standardized) - WINDOW + 1)
    check_x = np.stack(
        [standardized[start:start + WINDOW] for start in check_starts]
    )[..., np.newaxis]
    keras_check = (
        reference_model(check_x, training=False).numpy().reshape(-1).astype(np.float32) * scale + mean
    )
    last_window = traffic[-WINDOW:].astype(np.float32)

    metadata = {
        "window": WINDOW,
        "mean": mean,
        "scale": scale,
        "last_hour": str(timestamps[-1]),
        "model": os.path.basename(model_path),
    }
    np.savez_compressed(
        output_path,
        metadata=np.asarray(json.dumps(metadata)),
        rnn_kernel=rnn_weights[0],
        rnn_recurrent_kernel=rnn_weights[1],
        rnn_bias=rnn_weights[2],
        dense_kernel=dense_weights[0],
        dense_bias=dense_weights[1],
        check_x=check_x,
        keras_check=keras_check,
        last_window=last_window,
    )
    print(f"Exported {model_path} and preprocessing parameters to {output_path}")
    print(f"Cleaned observations: {len(traffic):,}; training observations: {train_size:,}")
    print(f"Scaler mean: {mean:.6f}; scale: {scale:.6f}")
    print(f"Embedded forecast window ends at {metadata['last_hour']}")

#performs the prediction using the weights from the .npz file and the input window.
def predict_scaled(windows, weights):
    inputs = np.asarray(windows, dtype=np.float32)
    if inputs.ndim != 3 or tuple(inputs.shape[1:]) != (WINDOW, 1):
        raise ValueError(f"Expected input shape (batch, {WINDOW}, 1); got {inputs.shape}.")
    hidden = np.zeros((inputs.shape[0], weights["rnn_recurrent_kernel"].shape[0]), dtype=np.float32)
    kernel = weights["rnn_kernel"]
    recurrent_kernel = weights["rnn_recurrent_kernel"]
    bias = weights["rnn_bias"]
    for timestep in range(WINDOW):
        hidden = np.tanh(inputs[:, timestep, :] @ kernel + hidden @ recurrent_kernel + bias)
    return (hidden @ weights["dense_kernel"] + weights["dense_bias"]).reshape(-1)
#computes the entire process of coverting the input window to a prediction
#via the predict_scaled function andt reports back with unscaled traffic numbers 
#and the timing information for the prediction.
def run_inference(weights_path, input_path, runs):
    with np.load(weights_path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        weights = {
            name: archive[name].astype(np.float32, copy=False)
            for name in (
                "rnn_kernel",
                "rnn_recurrent_kernel",
                "rnn_bias",
                "dense_kernel",
                "dense_bias",
            )
        }
        check_x = archive["check_x"]
        keras_check = archive["keras_check"]
        last_window = archive["last_window"]
        mean = float(metadata["mean"])
        scale = float(metadata["scale"])

    if metadata.get("window") != WINDOW or scale <= 0:
        raise ValueError("Weights file has invalid window or scaler metadata.")
    if input_path:
        last_window = _read_input_window(input_path)
        last_hour = "provided input window"
    else:
        last_hour = metadata["last_hour"]

    check_prediction = predict_scaled(check_x, weights) * scale + mean
    max_difference = float(np.max(np.abs(check_prediction - keras_check)))
    scaled_window = ((last_window.reshape(1, WINDOW, 1) - mean) / scale).astype(np.float32)
    forecast = float(predict_scaled(scaled_window, weights)[0] * scale + mean)

    for _ in range(10):
        predict_scaled(scaled_window, weights)
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        predict_scaled(scaled_window, weights)
        timings.append(time.perf_counter() - started)

    board_file = "/proc/device-tree/model"
    if os.path.exists(board_file):
        with open(board_file, encoding="utf-8", errors="replace") as file:
            device = file.read().strip("\x00\n ")
    else:
        device = platform.machine()
    print(f"{platform.node()} | {device} | Python {platform.python_version()} | NumPy {np.__version__}")
    print(
        f"last hour in the data: {last_hour} "
        f"({format(int(round(float(last_window[-1]))), ',')} traffic units) "
        "-> forecast for next hour\n"
    )
    parameter_count = sum(weight.size for weight in weights.values())
    print("%-24s %10s %19s %16s %16s" % (
        "model",
        "parameters",
        "max |NumPy-Keras|",
        "ms per forecast",
        "next hour (vehicles)",
    ))
    print("%-24s %10s %16.4f veh %16.3f %16s" % (
        "RNN",
        format(parameter_count, ","),
        max_difference,
        1000 * float(np.median(timings)),
        format(int(round(forecast)), ","),
    ))

#main method running all fucntions.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Export the Keras model and scaler on the host.")
    parser.add_argument("--model", default="rnn.keras", help="Keras model file used with --export.")
    parser.add_argument("--data", default="Metro_Interstate_Traffic_Volume.csv", help="Training CSV used with --export.")
    parser.add_argument("--output", default="jetson_rnn.npz", help="Exported weights file.")
    parser.add_argument("--weights", default="jetson_rnn.npz", help="Exported weights file used for inference.")
    parser.add_argument("--input", help=f"CSV with exactly {WINDOW} raw hourly traffic_volume values.")
    parser.add_argument("--runs", type=int, default=200, help="Number of forecasts used for latency measurement.")
    args = parser.parse_args()

    if args.export:
        export_model(args.model, args.data, args.output)
    else:
        if args.runs < 1:
            parser.error("--runs must be at least 1.")
        run_inference(args.weights, args.input, args.runs)


if __name__ == "__main__":
    main()