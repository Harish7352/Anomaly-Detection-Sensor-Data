import pandas as pd
import numpy as np
import time
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

data = pd.read_csv("sensor_data.csv")
features = ["temperature", "pressure", "vibration"]
X = data[features]
y_true = data["is_anomaly"]

start = time.time()
z_scores = np.abs((X - X.mean()) / X.std())
z_anomaly = (z_scores > 3).any(axis=1).astype(int)
z_time = time.time() - start

start = time.time()
iso = IsolationForest(contamination=0.05, random_state=42)
iso_pred = iso.fit_predict(X)
iso_anomaly = np.where(iso_pred == -1, 1, 0)
iso_scores = -iso.score_samples(X)
iso_time = time.time() - start

z_p = precision_score(y_true, z_anomaly)
z_r = recall_score(y_true, z_anomaly)
z_f = f1_score(y_true, z_anomaly)

i_p = precision_score(y_true, iso_anomaly)
i_r = recall_score(y_true, iso_anomaly)
i_f = f1_score(y_true, iso_anomaly)

results = data.copy()
results["zscore_anomaly"] = z_anomaly
results["isoforest_anomaly"] = iso_anomaly
results["iforest_score"] = iso_scores
results.to_csv("anomaly_results.csv", index=False)

with open("comparison_report.txt", "w") as f:
    f.write("Z-SCORE METHOD\n")
    f.write(f"Precision: {z_p:.3f}\nRecall: {z_r:.3f}\nF1: {z_f:.3f}\nTime: {z_time:.3f}s\n\n")
    f.write("ISOLATION FOREST METHOD\n")
    f.write(f"Precision: {i_p:.3f}\nRecall: {i_r:.3f}\nF1: {i_f:.3f}\nTime: {iso_time:.3f}s\n")

print("Results generated")
