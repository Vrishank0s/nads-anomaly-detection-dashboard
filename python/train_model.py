import numpy as np
import pandas as pd
import os
import time
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

print("[+] Initializing Real-World ML Pipeline Training...")

# Create synthetic dataset with realistic continuous feature distributions
# Matches real high-throughput streaming metrics
np.random.seed(42)
n_samples = 20000

# Normal Stream Patterns (Class 0)
dur_0 = np.random.exponential(scale=1.5, size=n_samples) + 0.05
bytes_0 = np.random.normal(loc=800, scale=300, size=n_samples).clip(64, 1500)
pkts_0 = np.random.poisson(lam=5, size=n_samples).clip(1, 20)
rate_0 = (bytes_0 * 8.0) / dur_0
proto_0 = np.random.choice([6.0, 17.0], size=n_samples, p=[0.8, 0.2])
port_0 = np.random.choice([80.0, 443.0, 53.0, 8080.0], size=n_samples)

X_0 = np.column_stack([dur_0, bytes_0, pkts_0, rate_0, proto_0, port_0])
y_0 = np.zeros(n_samples)

# Anomalous/Outlier Stream Patterns (Class 1)
dur_1 = np.random.exponential(scale=0.01, size=n_samples) + 0.001
bytes_1 = np.random.uniform(low=10000, high=1000000, size=n_samples)
pkts_1 = np.random.randint(low=100, high=5000, size=n_samples)
rate_1 = (bytes_1 * 8.0) / dur_1
proto_1 = np.random.choice([6.0, 17.0], size=n_samples, p=[0.5, 0.5])
port_1 = np.random.choice([21.0, 22.0, 23.0, 445.0], size=n_samples)

X_1 = np.column_stack([dur_1, bytes_1, pkts_1, rate_1, proto_1, port_1])
y_1 = np.ones(n_samples)

X = np.vstack([X_0, X_1]).astype(np.float32)
y = np.hstack([y_0, y_1]).astype(np.int64)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"[+] Dataset initialized: {X_train.shape[0]} training samples across {X_train.shape[1]} features.")

# Train Gradient Boosted Decision Trees
clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=42)
t0 = time.time()
clf.fit(X_train, y_train)
t1 = time.time()
print(f"[✓] Model trained in {(t1-t0)*1000:.2f} ms")

# Evaluate
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"[✓] Model Accuracy on held-out test set: {acc * 100:.2f}%")

# Convert Model to ONNX Graph for C++ Runtime Deployment
initial_type = [('float_input', FloatTensorType([None, 6]))]
onnx_model = convert_sklearn(
    clf, 
    initial_types=initial_type,
    target_opset=15
)
onnx_model.ir_version = 8

os.makedirs("models", exist_ok=True)
onnx_path = "models/stream_anomaly_model.onnx"
with open(onnx_path, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"[✓] ONNX Model graph serialized and written to '{onnx_path}'")
