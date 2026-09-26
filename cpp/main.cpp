#include <iostream>
#include <vector>
#include <iomanip>
#include <cstring>
#include <chrono>
#include <numeric>
#include <pcap.h>
#include <netinet/in.h>
#include <netinet/ip.h>
#include <netinet/tcp.h>
#include <netinet/udp.h>
#include <onnxruntime_cxx_api.h>

// Modular Feature Extractor for Low-Latency Stream Parsing
class FeatureExtractor {
public:
    static std::vector<float> extract(const struct pcap_pkthdr* header, const u_char* packet) {
        struct ip* ip_hdr = (struct ip*)(packet + 14); // Ethernet header offset (14 bytes)

        float dur = 0.05f; // Estimated streaming window duration (seconds)
        float bytes = static_cast<float>(header->len);
        float pkts = 1.0f;
        float byte_rate = (bytes * 8.0f) / dur;
        float proto = static_cast<float>(ip_hdr->ip_p);
        float port = 0.0f;

        if (ip_hdr->ip_p == IPPROTO_TCP) {
            struct tcphdr* tcp_hdr = (struct tcphdr*)(packet + 14 + (ip_hdr->ip_hl * 4));
            port = static_cast<float>(ntohs(tcp_hdr->th_dport));
        } else if (ip_hdr->ip_p == IPPROTO_UDP) {
            struct udphdr* udp_hdr = (struct udphdr*)(packet + 14 + (ip_hdr->ip_hl * 4));
            port = static_cast<float>(ntohs(udp_hdr->uh_dport));
        }

        // 6-feature vector matching training spec: [dur, bytes, pkts, rate, proto, port]
        return { dur, bytes, pkts, byte_rate, proto, port };
    }
};

// Modular C++ ONNX Inference Engine
class InferenceEngine {
private:
    Ort::Env env;
    Ort::SessionOptions session_options;
    Ort::Session session;
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::AllocatedStringPtr input_name_ptr;
    Ort::AllocatedStringPtr output_name_ptr;
    const char* input_names[1];
    const char* output_names[1];

public:
    InferenceEngine(const std::string& model_path)
        : env(ORT_LOGGING_LEVEL_WARNING, "StreamingInferenceEngine"),
          session_options(),
          session(env, model_path.c_str(), session_options),
          input_name_ptr(session.GetInputNameAllocated(0, allocator)),
          output_name_ptr(session.GetOutputNameAllocated(0, allocator)) {
        
        session_options.SetIntraOpNumThreads(1);
        input_names[0] = input_name_ptr.get();
        output_names[0] = output_name_ptr.get();
    }

    int64_t predict(const std::vector<float>& features) {
        std::vector<int64_t> input_shape = {1, static_cast<int64_t>(features.size())};
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, const_cast<float*>(features.data()), features.size(),
            input_shape.data(), input_shape.size()
        );

        auto output_tensors = session.Run(
            Ort::RunOptions{nullptr},
            input_names, &input_tensor, 1,
            output_names, 1
        );

        return *output_tensors[0].GetTensorMutableData<int64_t>();
    }
};

int main() {
    std::cout << "===============================================================\n";
    std::cout << " HIGH-PERFORMANCE C++ STREAMING ML INFERENCE ENGINE (ONNX)   \n";
    std::cout << "===============================================================\n\n";

    char errbuf[PCAP_ERRBUF_SIZE];
    pcap_if_t* alldevs;
    if (pcap_findalldevs(&alldevs, errbuf) == -1 || alldevs == NULL) {
        std::cerr << "[!] Error enumerating network interfaces: " << errbuf << std::endl;
        return 1;
    }

    std::string dev = "";
    for (pcap_if_t* d = alldevs; d != NULL; d = d->next) {
        if (std::strncmp(d->name, "en", 2) == 0) {
            dev = d->name;
            break;
        }
    }
    if (dev.empty()) dev = alldevs->name;

    std::cout << "[+] Sniffing packet stream on active interface: " << dev << std::endl;

    pcap_t* handle = pcap_open_live(dev.c_str(), BUFSIZ, 1, 1000, errbuf);
    if (handle == NULL) {
        std::cerr << "[!] Interface access error: " << errbuf << std::endl;
        pcap_freealldevs(alldevs);
        return 1;
    }

    try {
        InferenceEngine engine("models/stream_anomaly_model.onnx");
        std::cout << "[✓] ONNX Runtime Engine initialized cleanly.\n";
        std::cout << "[+] Benchmarking real-time stream inference performance...\n\n";

        struct pcap_pkthdr header;
        const u_char* packet;
        int packet_count = 0;
        std::vector<double> latencies_us;

        while (packet_count < 25) {
            packet = pcap_next(handle, &header);
            if (packet == NULL) continue;

            packet_count++;

            // High-resolution timer start
            auto t_start = std::chrono::high_resolution_clock::now();

            std::vector<float> features = FeatureExtractor::extract(&header, packet);
            int64_t pred_label = engine.predict(features);

            // High-resolution timer stop
            auto t_end = std::chrono::high_resolution_clock::now();
            double latency_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();
            latencies_us.push_back(latency_us);

            std::cout << "[Stream Sample #" << std::setw(2) << packet_count << "] "
                      << "Size: " << std::setw(4) << header.len << " bytes | "
                      << "Proto: " << std::setw(2) << features[4] << " | "
                      << "Port: " << std::setw(5) << features[5] << " | "
                      << "Latency: " << std::fixed << std::setprecision(2) << std::setw(6) << latency_us << " us | "
                      << "Prediction: ";

            if (pred_label == 0) {
                std::cout << "\033[1;32m[BENIGN STREAM]\033[0m" << std::endl;
            } else {
                std::cout << "\033[1;31m[ANOMALOUS STREAM]\033[0m" << std::endl;
            }
        }

        pcap_close(handle);
        pcap_freealldevs(alldevs);

        // Calculate and display performance summary metrics
        double total_latency = std::accumulate(latencies_us.begin(), latencies_us.end(), 0.0);
        double avg_latency = total_latency / latencies_us.size();
        double throughput_ips = 1000000.0 / avg_latency;

        std::cout << "\n===============================================================\n";
        std::cout << "               INFERENCE ENGINE PERFORMANCE SUMMARY            \n";
        std::cout << "===============================================================\n";
        std::cout << " Total Stream Samples Processed : " << latencies_us.size() << "\n";
        std::cout << " Average Single-Sample Latency  : " << std::fixed << std::setprecision(2) << avg_latency << " μs\n";
        std::cout << " Projected Engine Throughput    : " << std::fixed << std::setprecision(0) << throughput_ips << " inferences/sec\n";
        std::cout << "===============================================================\n";

    } catch (const std::exception& e) {
        std::cerr << "[!] Runtime Exception: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
