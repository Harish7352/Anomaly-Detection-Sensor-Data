# Anomaly Detection in Sensor Data

This project implements anomaly detection on synthetic industrial sensor data using two techniques:
1. Statistical Z-Score
2. Machine Learning based Isolation Forest

The dataset contains time-stamped readings for temperature, pressure and vibration sensors. Artificial anomalies were injected in the form of spikes and drops.

## Files
sensor_data_generator.py - Generates the sensor dataset  
anomaly_detection.py - Runs anomaly detection and evaluation  
sensor_data.csv - Generated sensor data  
anomaly_results.csv - Anomaly predictions and scores  
comparison_report.txt - Precision, Recall, F1-score and timing  

## How to Run
1. Install Python  
2. Install libraries:
pip install numpy pandas scikit-learn matplotlib  

3. Run:
python sensor_data_generator.py  
python anomaly_detection.py  

Results will be generated automatically.

Isolation Forest performs better than Z-Score because it captures multivariate patterns.
