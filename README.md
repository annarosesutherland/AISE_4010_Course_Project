# AISE_4010_Course_Project
Github Repository for the AISE 4010 Course Project. Group members: Anna Rose Sutherland, Anna Istratescu, Alexander Stralka, Tyler Beamish.

UPDATE BEFORE SUBMITTING REPO ON DEC 9th: Problem, dataset/source, setup, data placement/download, exact run order,
expected runtime and final commit.

## Deploy the traffic RNN to a Jetson

The project RNN is a 168-hour, single-feature SimpleRNN. Follow the NumPy deployment approach from Lab 6 so TensorFlow does not need to be installed on the Jetson. The exporter cleans and sorts the traffic series, removes duplicate timestamps, fills missing hours using the project's rules, and calculates the StandardScaler parameters from the chronological first 60% of the data.

On a computer with the project model, traffic CSV, TensorFlow, and pandas, export the weights and the training scaler:

```bash
python jettson.py --export --model rnn.keras --data Metro_Interstate_Traffic_Volume.csv --output jetson_rnn.npz
```

Create a destination folder and copy `jettson.py` and `jetson_rnn.npz` to the Jetson using its SSH username and IP:

```bash
ssh 4010a@192.168.137.26 "mkdir -p ~/traffic-rnn"
scp jettson.py jetson_rnn.npz 4010a@192.168.137.26:~/traffic-rnn/
```

In the Jetson SSH session, check that NumPy is available, then run:

```bash
cd ~/traffic-rnn
python3 -c "import numpy; print(numpy.__version__)"
python3 jettson.py --weights jetson_rnn.npz --runs 300
```

This prints a lab-style results row with parameter count, maximum NumPy/Keras difference, median milliseconds per forecast, and the next-hour traffic forecast. The default input is the last 168 cleaned observations in the training CSV; only NumPy is required for Jetson inference.

For new observations, create a CSV with a `traffic_volume` header and exactly 168 consecutive hourly values, oldest first, and run:

