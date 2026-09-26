import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

print("[+] Loading UNSW-NB15 Dataset...")
train_df = pd.read_csv("data/UNSW_NB15_training-set.csv")
test_df = pd.read_csv("data/UNSW_NB15_testing-set.csv")

# Core network flow features that C++ will compute from raw packets
selected_features = ['dur', 'sbytes', 'dbytes', 'spkts', 'dpkts', 'sload', 'dload']

X_train = train_df[selected_features].copy()
X_test = test_df[selected_features].copy()
y_test = test_df['label']

# 1. Feature Normalization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"[+] Training dataset shape: {X_train_scaled.shape}")

# 2. Train Isolation Forest Anomaly Detector
iso_forest = IsolationForest(n_estimators=100, contamination=0.3, random_state=42)
iso_forest.fit(X_train_scaled)

# 3. Model Accuracy Check
y_pred_raw = iso_forest.predict(X_test_scaled)
y_pred = np.where(y_pred_raw == -1, 1, 0)
accuracy = np.mean(y_pred == y_test)
print(f"[✓] Model Accuracy on held-out attack traffic: {accuracy * 100:.2f}%")

# 4. Export Model to ONNX Format for C++ (Specifying target_opset)
print("[+] Exporting model to ONNX format...")
initial_type = [('float_input', FloatTensorType([None, len(selected_features)]))]
target_opset = {'': 15, 'ai.onnx.ml': 3}

onnx_model = convert_sklearn(
    iso_forest, 
    initial_types=initial_type,
    target_opset=target_opset
)

with open("models/isolation_forest.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("[✓] Model successfully saved to 'models/isolation_forest.onnx'")
