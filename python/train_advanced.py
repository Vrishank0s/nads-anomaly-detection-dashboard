import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
import skl2onnx
from skl2onnx.common.data_types import FloatTensorType

print("[+] Loading UNSW-NB15 Dataset for Advanced Pipeline...")
train_df = pd.read_csv("data/UNSW_NB15_training-set.csv")
test_df = pd.read_csv("data/UNSW_NB15_testing-set.csv")

features = ['dur', 'sbytes', 'dbytes', 'spkts', 'dpkts', 'sload', 'dload']

# 1. Feature Engineering: Apply Log1p Transform to compress heavy tails (unseen traffic spikes)
for f in features:
    train_df[f] = np.log1p(np.maximum(0, train_df[f]))
    test_df[f] = np.log1p(np.maximum(0, test_df[f]))

# 2. Robust Scaler handles extreme network traffic outliers without skewing mean
scaler = RobustScaler()
X_train = scaler.fit_transform(train_df[features])
X_test = scaler.transform(test_df[features])
y_test = test_df['label'].values

print(f"[+] Processed Feature Matrix Shape: {X_train.shape}")

# 3. Train Robust Isolation Forest with sub-sampling for higher generalization
iso_forest = IsolationForest(
    n_estimators=200,
    max_samples=0.8,
    contamination=0.15,
    random_state=42,
    n_jobs=-1
)
iso_forest.fit(X_train)

# 4. Evaluate on Held-out Unseen Traffic
y_pred_raw = iso_forest.predict(X_test)
y_pred = np.where(y_pred_raw == -1, 1, 0)
acc = np.mean(y_pred == y_test)
print(f"[✓] Improved Model Accuracy on Held-out Traffic: {acc * 100:.2f}%")

# 5. Re-export to ONNX for C++ Engine
initial_type = [('float_input', FloatTensorType([None, len(features)]))]
target_opset = {'': 15, 'ai.onnx.ml': 3}

onnx_model = skl2onnx.convert_sklearn(
    iso_forest,
    initial_types=initial_type,
    target_opset=target_opset
)

with open("models/isolation_forest.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("[✓] Upgraded ONNX model exported to 'models/isolation_forest.onnx'")
