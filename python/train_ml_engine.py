import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType

print("[+] Loading UNSW-NB15 Dataset...")
train_df = pd.read_csv("data/UNSW_NB15_training-set.csv")
test_df = pd.read_csv("data/UNSW_NB15_testing-set.csv")

# Exclude metadata and non-predictive columns
drop_cols = ['id', 'label', 'attack_cat']
feature_cols = [c for c in train_df.columns if c not in drop_cols]

# Target vectors
y_train = train_df['label'].values
y_test = test_df['label'].values

# Encode categorical columns into integers
for col in ['proto', 'service', 'state']:
    if col in feature_cols:
        train_df[col] = train_df[col].astype('category').cat.codes
        test_df[col] = test_df[col].astype('category').cat.codes

X_train = train_df[feature_cols].fillna(0).astype(np.float32).values
X_test = test_df[feature_cols].fillna(0).astype(np.float32).values

num_features = X_train.shape[1]
print(f"[+] Total Features Processed: {num_features}")

# Train Gradient Boosted Trees
print("[+] Training Optimized XGBoost Engine...")
model = xgb.XGBClassifier(
    n_estimators=150,
    max_depth=8,
    learning_rate=0.08,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Comprehensive Evaluation
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)

print("\n=================== ML MODEL PERFORMANCE ===================")
print(f" ROC-AUC Score : {auc:.4f}")
print(" Confusion Matrix:")
print(f"   TN: {cm[0][0]} | FP: {cm[0][1]}")
print(f"   FN: {cm[1][0]} | TP: {cm[1][1]}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Anomaly']))
print("============================================================\n")

# Save feature list for downstream reference
with open("models/features.txt", "w") as f:
    f.write("\n".join(feature_cols))

# Export ONNX model for high-performance C++ deployment
print("[+] Exporting model to ONNX runtime format...")
initial_type = [('float_input', FloatTensorType([None, num_features]))]
onnx_model = onnxmltools.convert_xgboost(model, initial_types=initial_type)

with open("models/isolation_forest.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("[✓] ONNX model successfully saved to 'models/isolation_forest.onnx'")
