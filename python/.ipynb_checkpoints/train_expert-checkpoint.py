import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import classification_report, accuracy_score
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

print("[+] Loading UNSW-NB15 Dataset...")
train_df = pd.read_csv("data/UNSW_NB15_training-set.csv")
test_df = pd.read_csv("data/UNSW_NB15_testing-set.csv")

# Exclude metadata columns
ignore_cols = ['id', 'label', 'attack_cat']
feature_cols = [c for c in train_df.columns if c not in ignore_cols]

# Target vectors
y_train = train_df['label'].values
y_test = test_df['label'].values

# Encode string categories ('proto', 'service', 'state') into numeric integers
for col in ['proto', 'service', 'state']:
    if col in feature_cols:
        train_df[col] = train_df[col].astype('category').cat.codes
        test_df[col] = test_df[col].astype('category').cat.codes

X_train = train_df[feature_cols].fillna(0).astype(np.float32).values
X_test = test_df[feature_cols].fillna(0).astype(np.float32).values

print(f"[+] Total Features Utilized: {X_train.shape[1]}")

# Train Gradient Boosted Decision Engine
model = lgb.LGBMClassifier(
    n_estimators=300,
    max_depth=10,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1
)

print("[+] Training Gradient Boosted Model on ALL Dataset Features...")
model.fit(X_train, y_train)

# Model Performance Evaluation
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n[✓] Expert Model Accuracy on Unseen Traffic: {acc * 100:.2f}%\n")
print(classification_report(y_test, y_pred))

# Save feature mapping for C++ alignment
with open("models/features.txt", "w") as f:
    f.write("\n".join(feature_cols))

# Export directly to ONNX format
print("[+] Converting model to ONNX runtime format...")
initial_type = [('float_input', FloatTensorType([None, X_train.shape[1]]))]
onnx_model = convert_lightgbm(model, initial_types=initial_type)

with open("models/isolation_forest.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("[✓] Model successfully exported to 'models/isolation_forest.onnx'")
