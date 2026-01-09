# Visibility Prediction using LSTM, GRU and XGBoost

## Overview
This project focuses on short-term visibility prediction using meteorological time-series data. 
Deep learning models (LSTM, GRU) and a machine learning model (XGBoost) are implemented and compared 
to evaluate their performance.

## Models Used
- LSTM (Long Short-Term Memory)
- GRU (Gated Recurrent Unit)
- XGBoost

## Technologies
- Python
- TensorFlow / Keras
- Scikit-learn
- XGBoost
- Pandas, NumPy, Matplotlib

## Dataset
The dataset used in this project is not included in the repository due to size constraints.
Feature Description
station: ICAO airport code
datetime: Observation timestamp
wind_dir_deg: Wind direction (degrees)
wind_speed_kt / ms: Wind speed
visibility_m: Runway visibility in meters (target variable)
weather: Weather condition (FG, HZ, BR, etc.)
cloud / cloud_height_m: Cloud coverage and height
temp_c / dewpoint_c: Temperature and dew point
humidity_percent: Relative humidity
pressure_hpa: Surface pressure

## Author
Ankit Kesari
