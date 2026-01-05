import numpy as np
import pandas as pd

np.random.seed(42)

n_points = 1000
timestamps = pd.date_range(start="2025-01-01", periods=n_points, freq="min")

temperature = np.random.normal(50, 5, n_points)
pressure = np.random.normal(100, 10, n_points)
vibration = np.random.normal(5, 1, n_points)

labels = np.zeros(n_points)

anomaly_indices = np.random.choice(n_points, size=50, replace=False)
for i in anomaly_indices:
    temperature[i] += np.random.choice([20, -20])
    pressure[i] += np.random.choice([40, -40])
    vibration[i] += np.random.choice([5, -5])
    labels[i] = 1

data = pd.DataFrame({
    "timestamp": timestamps,
    "temperature": temperature,
    "pressure": pressure,
    "vibration": vibration,
    "is_anomaly": labels
})

data.to_csv("sensor_data.csv", index=False)
print("sensor_data.csv created")
