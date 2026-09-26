# Real-Time Network Anomaly Inference Engine (C++ / ONNX / XGBoost)

A high-performance machine learning inference engine designed for low-latency network anomaly detection. Trained in Python using XGBoost on the UNSW-NB15 dataset, serialized via ONNX, and executed in C++ using the ONNX Runtime API.

## Performance Benchmarks
* **Inference Latency:** 3.99 μs per sample
* **Throughput Capacity:** ~250,000 predictions/sec
* **Features Processed:** 42 network flow parameters

## Tech Stack
* **C++17** for high-throughput runtime inference
* **Python** (XGBoost, Scikit-learn, Pandas) for feature engineering and model training
* **ONNX Runtime** for cross-language model serialization
