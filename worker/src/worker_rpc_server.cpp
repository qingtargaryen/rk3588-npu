#include "network/worker_service.h"
#include <iostream>
#include <string>

static bool parse_address_port(const std::string& endpoint,
                               std::string& address,
                               int& port) {
    auto pos = endpoint.find(':');
    if (pos == std::string::npos) return false;
    address = endpoint.substr(0, pos);
    port = std::stoi(endpoint.substr(pos + 1));
    return true;
}

int main(int argc, char** argv) {
    WorkerService::ServiceConfig service_cfg;
    std::string model_dir;
    std::string endpoint = "0.0.0.0:5001";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mode") {
            if (++i >= argc) {
                std::cerr << "Missing value for --mode" << std::endl;
                return 1;
            }
            const std::string value = argv[i];
            if (value == "full") {
                service_cfg.mode = WorkerService::RuntimeMode::kFullModel;
            } else if (value == "head") {
                service_cfg.mode = WorkerService::RuntimeMode::kHead;
            } else if (value == "stage") {
                service_cfg.mode = WorkerService::RuntimeMode::kStage;
            } else if (value == "tail") {
                service_cfg.mode = WorkerService::RuntimeMode::kTail;
            } else {
                std::cerr << "Invalid --mode: " << value << std::endl;
                return 1;
            }
        } else if (arg == "--layer-begin" || arg == "--layer-end") {
            if (++i >= argc) {
                std::cerr << "Missing value for " << arg << std::endl;
                return 1;
            }
            const int value = std::stoi(argv[i]);
            if (arg == "--layer-begin") {
                service_cfg.layer_begin = value;
            } else {
                service_cfg.layer_end = value;
            }
        } else if (arg == "--backend") {
            if (++i >= argc) {
                std::cerr << "Missing value for --backend" << std::endl;
                return 1;
            }
            const std::string value = argv[i];
            if (value == "cpu") {
                service_cfg.backend = LinearBackend::CPU;
            } else if (value == "single") {
                service_cfg.backend = LinearBackend::NPU_SINGLE;
            } else if (value == "sharded") {
                service_cfg.backend = LinearBackend::NPU_SHARDED;
            } else if (value == "npu" || value == "auto") {
                service_cfg.backend = LinearBackend::NPU;
            } else {
                std::cerr << "Invalid --backend: " << value << std::endl;
                return 1;
            }
        } else if (model_dir.empty()) {
            model_dir = arg;
        } else {
            endpoint = arg;
        }
    }

    if (model_dir.empty()) {
        std::cerr << "Usage: " << argv[0]
                  << " [--mode full|head|stage|tail]"
                  << " [--layer-begin N --layer-end M]"
                  << " [--backend npu|cpu|single|sharded]"
                  << " <model_dir> [address:port]" << std::endl;
        return 1;
    }

    if (service_cfg.mode == WorkerService::RuntimeMode::kFullModel) {
        service_cfg.layer_begin = 0;
        service_cfg.layer_end = -1;
    } else if (service_cfg.layer_begin < 0 || service_cfg.layer_end < 0 ||
               service_cfg.layer_begin >= service_cfg.layer_end) {
        std::cerr << "head/stage/tail require valid --layer-begin/--layer-end"
                  << std::endl;
        return 1;
    }

    std::string address;
    int port = 0;
    if (!parse_address_port(endpoint, address, port)) {
        std::cerr << "Invalid endpoint: " << endpoint << std::endl;
        return 1;
    }

    WorkerService service;
    if (!service.register_service(address, port, model_dir, service_cfg)) {
        std::cerr << "Failed to start worker RPC service." << std::endl;
        return 1;
    }

    std::cout << "Worker RPC server listening on " << address << ":" << port << std::endl;
    std::cout << "Type ENTER to stop." << std::endl;
    std::string line;
    std::getline(std::cin, line);

    return 0;
}
