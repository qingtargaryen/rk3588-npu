#include "network/rpc_client.h"

#include <distributed/protocol.h>

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool is_stop_token(int token_id) {
    return token_id == 151645 || token_id == 151643;
}

std::string join_ids(const std::vector<int>& ids) {
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) out += " ";
        out += std::to_string(ids[i]);
    }
    return out;
}

void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " --head <endpoint> --tail <endpoint>"
        << " [--stage <endpoint> ...] --max-new <n> --tokens <id...>" << std::endl;
    std::cerr
        << "Example: " << argv0
        << " --head 127.0.0.1:5001 --stage 127.0.0.1:5002"
        << " --tail 169.254.1.217:5004 --max-new 32"
        << " --tokens 151644 8948 198" << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    std::string head_endpoint;
    std::string tail_endpoint;
    std::vector<std::string> stage_endpoints;
    std::vector<int> prompt_ids;
    int max_new_tokens = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--head" || arg == "--tail" || arg == "--stage" ||
            arg == "--max-new") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << std::endl;
                return 1;
            }
            const std::string value = argv[++i];
            if (arg == "--head") {
                head_endpoint = value;
            } else if (arg == "--tail") {
                tail_endpoint = value;
            } else if (arg == "--stage") {
                stage_endpoints.push_back(value);
            } else {
                max_new_tokens = std::atoi(value.c_str());
            }
        } else if (arg == "--tokens") {
            for (++i; i < argc; ++i) {
                char* end = nullptr;
                const long value = std::strtol(argv[i], &end, 10);
                if (end == argv[i] || *end != '\0') {
                    std::cerr << "Invalid token id: " << argv[i] << std::endl;
                    return 1;
                }
                prompt_ids.push_back(static_cast<int>(value));
            }
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            print_usage(argv[0]);
            return 1;
        }
    }

    if (head_endpoint.empty() || tail_endpoint.empty() || prompt_ids.empty() ||
        max_new_tokens <= 0) {
        print_usage(argv[0]);
        return 1;
    }

    RpcClient head_client;
    RpcClient tail_client;
    if (!head_client.connect(head_endpoint) || !tail_client.connect(tail_endpoint)) {
        std::cerr << "connect head/tail failed" << std::endl;
        return 1;
    }

    std::vector<RpcClient> stage_clients(stage_endpoints.size());
    for (size_t i = 0; i < stage_endpoints.size(); ++i) {
        if (!stage_clients[i].connect(stage_endpoints[i])) {
            std::cerr << "connect stage failed: " << stage_endpoints[i] << std::endl;
            return 1;
        }
    }

    // 每次生成前清空三段 KV，避免上一次请求的状态残留。
    if (!head_client.send_reset_cache() || !tail_client.send_reset_cache()) {
        std::cerr << "reset head/tail cache failed" << std::endl;
        return 1;
    }
    for (size_t i = 0; i < stage_clients.size(); ++i) {
        if (!stage_clients[i].send_reset_cache()) {
            std::cerr << "reset stage cache failed: " << stage_endpoints[i] << std::endl;
            return 1;
        }
    }

    std::vector<int> generated_ids;
    std::vector<int> current_input = prompt_ids;

    for (int step = 0; step < max_new_tokens; ++step) {
        distributed::TokensToHiddenRequest head_req;
        head_req.context.session_id = "distributed-token-demo";
        head_req.context.request_id = static_cast<uint64_t>(step + 1);
        head_req.context.route.pos_base = static_cast<int32_t>(
            prompt_ids.size() + generated_ids.size() - current_input.size());
        head_req.input_token_ids.assign(current_input.begin(), current_input.end());

        distributed::TokensToHiddenResponse head_resp;
        if (!head_client.send_tokens_to_hidden(head_req, head_resp) ||
            !distributed::is_success(head_resp.status)) {
            std::cerr << "head failed: " << head_resp.message << std::endl;
            return 1;
        }

        distributed::TensorPayload hidden = head_resp.output_tensor;
        const int32_t pos_base = head_req.context.route.pos_base;
        for (size_t i = 0; i < stage_clients.size(); ++i) {
            distributed::StageForwardRequest stage_req;
            stage_req.context = head_req.context;
            stage_req.context.route.hop_index = static_cast<int32_t>(i + 1);
            stage_req.context.route.pos_base = pos_base;
            stage_req.input_tensor = hidden;

            distributed::StageForwardResponse stage_resp;
            if (!stage_clients[i].send_forward_stage(stage_req, stage_resp) ||
                !distributed::is_success(stage_resp.status)) {
                std::cerr << "stage failed: " << stage_resp.message << std::endl;
                return 1;
            }
            hidden = stage_resp.output_tensor;
        }

        distributed::HiddenToTokenRequest tail_req;
        tail_req.context = head_req.context;
        tail_req.context.route.hop_index = static_cast<int32_t>(stage_clients.size() + 1);
        tail_req.context.route.pos_base = pos_base;
        tail_req.input_tensor = hidden;

        distributed::HiddenToTokenResponse tail_resp;
        if (!tail_client.send_hidden_to_token(tail_req, tail_resp) ||
            !distributed::is_success(tail_resp.status)) {
            std::cerr << "tail failed: " << tail_resp.message << std::endl;
            return 1;
        }

        const int token_id = tail_resp.output_token_id;
        generated_ids.push_back(token_id);
        std::cerr << "step=" << step << " token_id=" << token_id << std::endl;
        if (is_stop_token(token_id)) {
            break;
        }
        current_input.assign(1, token_id);
    }

    std::cout << "generated: " << join_ids(generated_ids) << std::endl;
    return 0;
}
