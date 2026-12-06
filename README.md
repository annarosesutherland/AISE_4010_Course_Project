# AISE 4010 Course Project

Group 3: Anna Rose Sutherland, Anna Istratescu, Alexander Stralka, Tyler Beamish

## Problem
Predict hourly interstate traffic volume (1-hour-ahead forecasting using a 168-hour lookback window) on the Metro Interstate Traffic Volume dataset, comparing statistical baselines (Seasonal Naive, ARIMA, SARIMA) and deep learning models (MLP, CNNs, RNN, LSTMs, GRU, TCN, Transformer), along with uncertainty, robustness, and Jetson edge deployment.

## Dataset / Source
- Metro Interstate Traffic Volume dataset: https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
- Included in this repository as `Metro_Interstate_Traffic_Volume.csv`

## Setup
Required dependencies:
Found in `requirements.txt`

## Data Placement / Download
`Metro_Interstate_Traffic_Volume.csv` is already in the repository root directory where `AISE4010_Project_Group03.ipynb` loads it. If downloading manually from the UCI link above, place `Metro_Interstate_Traffic_Volume.csv` in the root folder.

## Exact Run Order
Run `AISE4010_Project_Group03.ipynb` top-to-bottom from start to finish in Jupyter Notebook.

## Expected Runtime
~5 hours for a full top-to-bottom run.

## Final Commit Hash
`4b979af94b0997cfe3af4994fe89e0f22f957065`