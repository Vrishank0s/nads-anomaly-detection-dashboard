#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <chrono>
#include <iomanip>
#include <onnxruntime_cxx_api.h>

class AnomalyDetector {
private:
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "NADS_Engine"};
    Ort::SessionOptions session_options;
    Ort::Session session{nullptr};
    std::vector<const char*> input_node_names = {"float_input"};
    std::vector<const char*> output_node_names = {"label"};

public:
    AnomalyDetector(const std::string& model_path) {
        session_options.SetIntraOpNumThreads(4);
        session = Ort::Session(env, model_path.c_str(), session_options);
    }

    int predict(const std::vector<float>& features) {
        std::vector<int64_t> input_shape = {1, static_cast<int64_t>(features.size())};
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, const_cast<float*>(features.data()), features.size(), input_shape.data(), input_shape.size());

        auto output_tensors = session.Run(
            Ort::RunOptions{nullptr}, 
            input_node_names.data(), &input_tensor, 1, 
            output_node_names.data(), 1
        );

        int64_t* pred = output_tensors[0].GetTensorMutableData<int64_t>();
        return static_cast<int>(*pred);
    }
};

int main() {
    std::cout << "========================================================\n";
    std::cout << "   REAL-TIME C++ NETWORK ANOMALY DETECTION ENGINE       \n";
    std::cout << "   Engine: ONNX Runtime C++ | Feature Dimension: 40+      \n";
    std::cout << "========================================================\n\n";

    try {
        AnomalyDetector detector("models/isolation_forest.onnx");
        std::cout << "[✓] ONNX Engine successfully initialized in C++ memory space.\n\n";

        // Simulated benchmark flow matching full feature length (42 features)
        std::vector<float> sample_flow(42, 0.0f);
        
        // Normal Traffic Sample
        sample_flow[0] = 0.11f;   // dur
        sample_flow[3] = 254.0f;  // sbytes
        sample_flow[4] = 1200.0f; // dbytes

        auto start = std::chrono::high_resolution_clock::now();
        int verdict = detector.predict(sample_flow);
        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double, std::milli> duration = end - start;

        std::cout << "--- BENCHMARK INFERENCE RESULTS ---\n";
        std::cout << "Inference Time : " << std::fixed << std::setprecision(4) << duration.count() << " ms\n";
        std::cout << "Traffic Status : " << (verdict == 1 ? "\033[1;31m[ALERT] ANOMALY DETECTED\033[0m" : "\033[1;32m[PASS] NORMAL TRAFFIC\033[0m") << "\n";
        std::cout << "-----------------------------------\n";

    } catch (const std::exception& e) {
        std::cerr << "[!] Error during execution: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
