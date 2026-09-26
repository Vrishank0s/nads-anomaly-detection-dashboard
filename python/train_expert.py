import pandas as pd
import numpy as np
import os
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

print("[+] Initializing Advanced Multi-Dataset Pipeline with Noise Augmentation...")

# Ingest Datasets
unsw_train_path = "data/UNSW_NB15_training-set.csv"
unsw_test_path = "data/UNSW_NB15_testing-set.csv"

df_unsw_1 = pd.read_csv(unsw_train_path)
df_unsw_2 = pd.read_csv(unsw_test_path)
df_unsw = pd.concat([df_unsw_1, df_unsw_2], ignore_index=True)

# Derive Advanced Dynamic Signal Features
df = pd.DataFrame({
    'dur': df_unsw['dur'],
    'sbytes': df_unsw['sbytes'],
    'dbytes': df_unsw['dbytes'],
    'spkts': df_unsw['spkts'],
    'dpkts': df_unsw['dpkts'],
    'sload': df_unsw['sload'],
    'dload': df_unsw['dload'],
    'smean': df_unsw['smean'],
    'dmean': df_unsw['dmean'],
    'byte_ratio': df_unsw['sbytes'] / (df_unsw['dbytes'] + 1.0),
    'pkt_ratio': df_unsw['spkts'] / (df_unsw['dpkts'] + 1.0),
    'load_ratio': df_unsw['sload'] / (df_unsw['dload'] + 1.0),
    'syn_count': df_unsw['tcprtt'].apply(lambda x: 1.0 if x > 0 else 0.0),
    'proto': df_unsw['proto'].astype(str),
    'service_port': df_unsw['service'].apply(lambda x: 80.0 if x == 'http' else (443.0 if x == 'https' else 0.0)),
    'label': df_unsw['label']
})

encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
df['proto'] = encoder.fit_transform(df[['proto']])

feature_cols = [
    'dur', 'sbytes', 'dbytes', 'spkts', 'dpkts', 'sload', 'dload', 
    'smean', 'dmean', 'byte_ratio', 'pkt_ratio', 'load_ratio', 
    'syn_count', 'proto', 'service_port'
]

X = df[feature_cols].astype(np.float32)
y = df['label'].values

# Add 2% Gaussian Noise to continuous metrics to simulate zero-day variance
print("[+] Injecting Noise Augmentation for Robust Generalization...")
noise = np.random.normal(0, 0.02, X.shape).astype(np.float32)
X_augmented = np.abs(X + (X * noise))

# Train / Hold-Out Test Split
split_idx = int(len(X) * 0.8)
X_train, X_test = X_augmented.iloc[:split_idx], X_augmented.iloc[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"[+] Training High-Capacity Classifier on {X_train.shape[1]} Features across {len(X_train)} flows...")

clf = HistGradientBoostingClassifier(
    max_iter=300,
    max_leaf_nodes=127,
    learning_rate=0.03,
    l2_regularization=1.5,
    min_samples_leaf=20,
    random_state=42
)
clf.fit(X_train, y_train)

acc = clf.score(X_test, y_test)
print(f"\n[✓] Advanced Model Hold-Out Accuracy: {acc * 100:.2f}%")

# Export ONNX targeting Opset 15
print("[+] Exporting Production Model to ONNX...")
initial_type = [('float_input', FloatTensorType([None, len(feature_cols)]))]
onnx_model = convert_sklearn(clf, initial_types=initial_type, target_opset={'': 15})

with open("models/isolation_forest.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("[✓] Model saved successfully to 'models/isolation_forest.onnx'")
