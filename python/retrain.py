import pandas as pd
import numpy as np
import xgboost as xgb
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType

print("[+] Loading dataset...")
train_df = pd.read_csv("data/UNSW_NB15_training-set.csv")
test_df = pd.read_csv("data/UNSW_NB15_testing-set.csv")

# Select 15 numerical features
numeric_features = [
    'dur', 'sbytes', 'dbytes', 'spkts', 'dpkts', 
    'sload', 'dload', 'smean', 'dmean', 'rate', 
    'synack', 'ackdat', 'tcprtt', 'sttl', 'dttl'
]

# Convert explicitly to raw numpy float32 matrices (strips string column names)
X_train = train_df[numeric_features].astype(np.float32).values
y_train = train_df['label'].astype(int).values

X_test = test_df[numeric_features].astype(np.float32).values
y_test = test_df['label'].astype(int).values

print(f"[+] Training matrix shape: {X_train.shape}")

model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)

print("[+] Fitting XGBoost model...")
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print(f"\n[✓] Retrained Model Accuracy: {acc * 100:.2f}%\n")

# Convert to ONNX with positional feature indices
initial_type = [('float_input', FloatTensorType([None, 15]))]
onnx_model = onnxmltools.convert_xgboost(model, initial_types=initial_type)

with open("models/isolation_forest.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("[✓] ONNX model successfully exported!")
