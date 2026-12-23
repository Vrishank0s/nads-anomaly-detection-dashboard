"""
NADS API - a small Flask wrapper around the ONNX anomaly model.

Run from the NADS project folder (needs: pip install flask waitress):
    python3 api/server.py
Then open http://127.0.0.1:5001/api/health
"""
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "isolation_forest.onnx"
FEATURES_PATH = ROOT / "models" / "features.txt"
TEST_CSV = ROOT / "data" / "UNSW_NB15_testing-set.csv"

app = Flask(__name__)

# ---------- load model, feature names and sample data once at start-up ----------
FEATURES = [line.strip() for line in FEATURES_PATH.read_text().splitlines() if line.strip()]
session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name

# Prepare the test set exactly like python/train_ml_engine.py does
_test_df = pd.read_csv(TEST_CSV)
for col in ["proto", "service", "state"]:
    if col in FEATURES:
        _test_df[col] = _test_df[col].astype("category").cat.codes
X_SAMPLES = _test_df[FEATURES].fillna(0).astype(np.float32).values
Y_SAMPLES = _test_df["label"].values
ATTACK_CATS = _test_df["attack_cat"].values


# ---------- helpers ----------
def run_model(X):
    """Run the ONNX model. Returns labels, anomaly probabilities and time taken in ms."""
    start = time.perf_counter()
    outputs = session.run(None, {INPUT_NAME: np.asarray(X, dtype=np.float32)})
    elapsed_ms = (time.perf_counter() - start) * 1000
    labels = np.asarray(outputs[0]).astype(int)
    probs = outputs[1]
    if isinstance(probs, list):  # ZipMap style: list of {class: probability}
        scores = [float(p[1]) for p in probs]
    else:
        scores = np.asarray(probs)[:, 1].astype(float).tolist()
    return labels, scores, elapsed_ms


def verdict(label):
    return "anomaly" if int(label) == 1 else "benign"


# Only these front-end addresses may call the API from a browser (React dev servers)
ALLOWED_ORIGINS = {
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://nads-anomaly-detection-dashboard.vercel.app",
}
app.config["MAX_CONTENT_LENGTH"] = 1_000_000  # reject request bodies larger than 1 MB


@app.after_request
def add_security_headers(response):
    origin = request.headers.get("Origin")
    if origin in ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Vary"] = "Origin"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


# ---------- routes ----------
@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_PATH.name,
                    "feature_count": len(FEATURES), "sample_records": len(X_SAMPLES)})


@app.route("/api/features")
def features():
    return jsonify({"features": FEATURES})


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True)
    if not body or "features" not in body:
        return jsonify({"error": 'Send JSON like {"features": [42 numbers]}'}), 400
    X = np.array(body["features"], dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.shape[1] != len(FEATURES):
        return jsonify({"error": f"Expected {len(FEATURES)} features, got {X.shape[1]}"}), 400
    labels, scores, ms = run_model(X)
    return jsonify({
        "predictions": [{"label": int(l), "verdict": verdict(l), "anomaly_probability": round(s, 4)}
                        for l, s in zip(labels, scores)],
        "inference_ms": round(ms, 3),
    })


@app.route("/api/stream")
def stream():
    """Random real records from the test set with the model's verdict, for the dashboard feed."""
    n = min(max(request.args.get("n", default=20, type=int), 1), 200)
    idx = np.random.choice(len(X_SAMPLES), size=n, replace=False)
    labels, scores, ms = run_model(X_SAMPLES[idx])
    records = []
    for i, l, s in zip(idx, labels, scores):
        records.append({
            "id": int(i),
            "predicted": verdict(l),
            "actual": verdict(Y_SAMPLES[i]),
            "attack_type": str(ATTACK_CATS[i]),
            "anomaly_probability": round(s, 4),
            "correct": int(l) == int(Y_SAMPLES[i]),
            "features": {name: float(v) for name, v in zip(FEATURES, X_SAMPLES[i])},
        })
    return jsonify({"records": records, "inference_ms": round(ms, 3)})


@app.route("/api/summary")
def summary():
    """Overall numbers for the dashboard cards, computed on a random sample of the test set."""
    n = min(max(request.args.get("n", default=2000, type=int), 100), 20000)
    idx = np.random.choice(len(X_SAMPLES), size=n, replace=False)
    labels, scores, ms = run_model(X_SAMPLES[idx])
    actual = Y_SAMPLES[idx]
    flagged = int(labels.sum())
    return jsonify({
        "records_checked": n,
        "anomalies_flagged": flagged,
        "benign": n - flagged,
        "accuracy": round(float((labels == actual).mean()), 4),
        "avg_inference_ms_per_record": round(ms / n, 5),
    })


if __name__ == "__main__":
    # Production-grade server (waitress), debug mode OFF, reachable only from this computer.
    # Port 5001: on newer macOS, port 5000 is used by AirPlay Receiver.
    from waitress import serve

    print("NADS API running on http://127.0.0.1:5001  (press Ctrl+C to stop)")
    serve(app, host="127.0.0.1", port=5001, threads=4)
