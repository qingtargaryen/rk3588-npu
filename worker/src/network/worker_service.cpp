#include "network/worker_service.h"

#include <api/generation_config.h>
#include <ops/op_cast.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <utility>
#include <vector>

namespace {

const char* mode_to_cstr(WorkerService::RuntimeMode mode) {
    switch (mode) {
    case WorkerService::RuntimeMode::kFullModel:
        return "full";
    case WorkerService::RuntimeMode::kHead:
        return "head";
    case WorkerService::RuntimeMode::kStage:
        return "stage";
    case WorkerService::RuntimeMode::kTail:
        return "tail";
    default:
        return "unknown";
    }
}

GenerationConfig make_generation_config(const distributed::GenerationParameters& params) {
    GenerationConfig cfg;
    cfg.max_new_tokens = params.max_new_tokens;
    cfg.repetition_window = params.repetition_window;
    return cfg;
}

const char* status_to_cstr(distributed::StatusCode status) {
    switch (status) {
    case distributed::StatusCode::kOk:
        return "OK";
    case distributed::StatusCode::kError:
        return "ERROR";
    case distributed::StatusCode::kUnsupported:
        return "UNSUPPORTED";
    default:
        return "UNKNOWN";
    }
}

std::string make_request_brief(const distributed::GenerateTokensRequest& request) {
    std::ostringstream oss;
    oss << "input_tokens=" << request.input_token_ids.size()
        << " max_new_tokens=" << request.generation.max_new_tokens
        << " repetition_window=" << request.generation.repetition_window;
    return oss.str();
}

std::string make_stage_brief(const distributed::StageForwardRequest& request) {
    std::ostringstream oss;
    oss << "dtype=" << static_cast<int>(request.input_tensor.dtype)
        << " shape=[";
    for (size_t i = 0; i < request.input_tensor.shape.size(); ++i) {
        if (i != 0) {
            oss << ",";
        }
        oss << request.input_tensor.shape[i];
    }
    oss << "] bytes=" << request.input_tensor.bytes.size();
    return oss.str();
}

// 把协议里的 hidden tensor 统一转成 FP16，供 stage / tail 使用。
bool decode_tensor_payload(const distributed::TensorPayload& tensor,
                           std::vector<uint16_t>& input_f16,
                           int& seq,
                           int& hidden,
                           std::string& error) {
    if (tensor.shape.size() != 2) {
        error = "input tensor must have shape [seq, hidden]";
        return false;
    }
    seq = tensor.shape[0];
    hidden = tensor.shape[1];
    if (seq <= 0 || hidden <= 0) {
        error = "invalid input tensor shape";
        return false;
    }

    const size_t elements = static_cast<size_t>(seq) * static_cast<size_t>(hidden);
    if (tensor.dtype == distributed::TensorDataType::kFloat16) {
        if (tensor.bytes.size() != elements * sizeof(uint16_t)) {
            error = "input bytes size does not match FP16 tensor shape";
            return false;
        }
        input_f16.resize(elements);
        std::memcpy(input_f16.data(), tensor.bytes.data(), tensor.bytes.size());
    } else if (tensor.dtype == distributed::TensorDataType::kFloat32) {
        if (tensor.bytes.size() != elements * sizeof(float)) {
            error = "input bytes size does not match FP32 tensor shape";
            return false;
        }
        input_f16.resize(elements);
        op_f32_to_f16(reinterpret_cast<const float*>(tensor.bytes.data()),
                      input_f16.data(),
                      static_cast<int>(elements));
    } else {
        error = "input tensor dtype must be FP16 or FP32";
        return false;
    }
    return true;
}

size_t common_prefix_len(const std::vector<int32_t>& lhs, const std::vector<int>& rhs) {
    const size_t limit = std::min(lhs.size(), rhs.size());
    size_t index = 0;
    while (index < limit && lhs[index] == rhs[index]) {
        ++index;
    }
    return index;
}

}  // namespace

WorkerService::WorkerService()
    : loaded_(false) {}

WorkerService::~WorkerService() {
    rpc_server_.stop();
}

bool WorkerService::register_service(const std::string& address,
                                     int port,
                                     const std::string& model_dir) {
    return register_service(address, port, model_dir, ServiceConfig{});
}

bool WorkerService::register_service(const std::string& address,
                                     int port,
                                     const std::string& model_dir,
                                     const ServiceConfig& service_cfg) {
    service_cfg_ = service_cfg;

    LLMEngine::PartitionConfig partition;
    partition.layer_begin = service_cfg_.layer_begin;
    partition.layer_end = service_cfg_.layer_end;
    partition.include_embedding =
        (service_cfg_.mode == RuntimeMode::kFullModel ||
         service_cfg_.mode == RuntimeMode::kHead);
    partition.include_final_norm_and_head =
        (service_cfg_.mode == RuntimeMode::kFullModel ||
         service_cfg_.mode == RuntimeMode::kTail);

    if (!engine_.load(model_dir, service_cfg_.backend, partition)) {
        std::cerr << "[WorkerService] failed to load model: " << model_dir << std::endl;
        return false;
    }
    loaded_ = true;
    std::printf("[WorkerService] mode=%s layers=[%d,%d) backend=%d\n",
                mode_to_cstr(service_cfg_.mode),
                service_cfg_.layer_begin,
                service_cfg_.layer_end,
                static_cast<int>(service_cfg_.backend));
    return rpc_server_.start(address, port, [this](const std::string& request, const ClientEndpoint& client) {
        return handle_request(request, client);
    });
}

distributed::GenerateTokensResponse WorkerService::handle_generate_tokens(
    const distributed::GenerateTokensRequest& request) {
    distributed::GenerateTokensResponse response;
    response.context = request.context;

    if (request.input_token_ids.empty()) {
        response.status = distributed::StatusCode::kError;
        response.message = "input_token_ids is empty";
        return response;
    }

    std::vector<int> effective_input_ids(request.input_token_ids.begin(), request.input_token_ids.end());
    bool cache_reused = false;
    int32_t reused_tokens = 0;
    if (!request.context.session_id.empty()) {
        const auto cached_it = session_caches_.find(request.context.session_id);
        if (active_session_id_ != request.context.session_id) {
            if (cached_it != session_caches_.end() &&
                engine_.restore_kv_state(cached_it->second.kv_state)) {
                active_session_id_ = request.context.session_id;
                cached_prompt_ids_ = cached_it->second.cached_prompt_ids;
            } else {
                engine_.reset();
                active_session_id_ = request.context.session_id;
                cached_prompt_ids_.clear();
            }
        }

        const size_t prefix_len = common_prefix_len(request.input_token_ids, cached_prompt_ids_);
        if (prefix_len == cached_prompt_ids_.size() &&
            prefix_len < request.input_token_ids.size()) {
            effective_input_ids.assign(request.input_token_ids.begin() + static_cast<std::ptrdiff_t>(prefix_len),
                                       request.input_token_ids.end());
            cache_reused = true;
            reused_tokens = static_cast<int32_t>(prefix_len);
        } else if (prefix_len != cached_prompt_ids_.size()) {
            engine_.reset();
            cached_prompt_ids_.clear();
            effective_input_ids.assign(request.input_token_ids.begin(), request.input_token_ids.end());
        }
    } else {
        engine_.reset();
        active_session_id_.clear();
        cached_prompt_ids_.clear();
    }

    const GenerationConfig cfg = make_generation_config(request.generation);
    const auto generation = engine_.generate(
        effective_input_ids,
        cfg,
        nullptr);

    response.status = distributed::StatusCode::kOk;
    response.output_token_ids.assign(generation.output_ids.begin(), generation.output_ids.end());
    response.prefill_tokens = generation.prefill_tokens;
    response.decode_tokens = generation.decode_tokens;
    response.prefill_ms = generation.prefill_ms;
    response.decode_ms = generation.decode_ms;
    response.hit_stop = generation.hit_stop;
    response.hit_repetition = generation.hit_repetition;
    if (!request.context.session_id.empty()) {
        cached_prompt_ids_.assign(request.input_token_ids.begin(), request.input_token_ids.end());
        cached_prompt_ids_.insert(cached_prompt_ids_.end(),
                                  generation.output_ids.begin(),
                                  generation.output_ids.end());
        SessionCacheEntry entry;
        entry.kv_state = engine_.snapshot_kv_state();
        entry.cached_prompt_ids = cached_prompt_ids_;
        session_caches_[request.context.session_id] = std::move(entry);
        response.message =
            std::string("cache_reused=") + (cache_reused ? "1" : "0") +
            " reused_tokens=" + std::to_string(reused_tokens) +
            " effective_prefill_tokens=" + std::to_string(effective_input_ids.size());
    }
    return response;
}

distributed::TokensToHiddenResponse WorkerService::handle_tokens_to_hidden(
    const distributed::TokensToHiddenRequest& request) {
    distributed::TokensToHiddenResponse response;
    response.context = request.context;

    if (service_cfg_.mode != RuntimeMode::kHead ||
        !engine_.supports_tokens_to_hidden()) {
        response.status = distributed::StatusCode::kUnsupported;
        response.message = "worker instance is not running in head mode";
        return response;
    }
    if (request.input_token_ids.empty()) {
        response.status = distributed::StatusCode::kError;
        response.message = "input_token_ids is empty";
        return response;
    }

    std::vector<uint16_t> output_f16;
    std::string error;
    if (!engine_.forward_tokens_to_hidden(
            std::vector<int>(request.input_token_ids.begin(),
                             request.input_token_ids.end()),
            output_f16,
            &error)) {
        response.status = distributed::StatusCode::kError;
        response.message = error.empty() ? "tokens_to_hidden failed" : error;
        return response;
    }

    response.status = distributed::StatusCode::kOk;
    response.output_tensor.dtype = distributed::TensorDataType::kFloat16;
    response.output_tensor.shape = {
        static_cast<int32_t>(request.input_token_ids.size()),
        static_cast<int32_t>(engine_.hidden_size())
    };
    response.output_tensor.bytes.resize(output_f16.size() * sizeof(uint16_t));
    std::memcpy(response.output_tensor.bytes.data(),
                output_f16.data(),
                response.output_tensor.bytes.size());
    return response;
}

distributed::StageForwardResponse WorkerService::handle_stage_forward(
    const distributed::StageForwardRequest& request) {
    distributed::StageForwardResponse response;
    response.context = request.context;

    if (service_cfg_.mode != RuntimeMode::kStage ||
        !engine_.supports_stage_forward()) {
        response.status = distributed::StatusCode::kUnsupported;
        response.message = "worker instance is not running in stage mode";
        return response;
    }

    int seq = 0;
    int hidden = 0;
    std::vector<uint16_t> input_f16;
    std::string error;
    if (!decode_tensor_payload(request.input_tensor, input_f16, seq, hidden, error)) {
        response.status = distributed::StatusCode::kError;
        response.message = error;
        return response;
    }

    std::vector<uint16_t> output_f16;
    if (!engine_.forward_hidden_states(input_f16,
                                       seq,
                                       request.context.route.pos_base,
                                       output_f16,
                                       &error)) {
        response.status = distributed::StatusCode::kError;
        response.message = error.empty() ? "stage forward failed" : error;
        return response;
    }

    response.status = distributed::StatusCode::kOk;
    response.output_tensor.dtype = distributed::TensorDataType::kFloat16;
    response.output_tensor.shape = request.input_tensor.shape;
    response.output_tensor.bytes.resize(output_f16.size() * sizeof(uint16_t));
    std::memcpy(response.output_tensor.bytes.data(),
                output_f16.data(),
                response.output_tensor.bytes.size());
    return response;
}

distributed::HiddenToTokenResponse WorkerService::handle_hidden_to_token(
    const distributed::HiddenToTokenRequest& request) {
    distributed::HiddenToTokenResponse response;
    response.context = request.context;

    if (service_cfg_.mode != RuntimeMode::kTail ||
        !engine_.supports_hidden_to_token()) {
        response.status = distributed::StatusCode::kUnsupported;
        response.message = "worker instance is not running in tail mode";
        return response;
    }

    int seq = 0;
    int hidden = 0;
    std::vector<uint16_t> input_f16;
    std::string error;
    if (!decode_tensor_payload(request.input_tensor, input_f16, seq, hidden, error)) {
        response.status = distributed::StatusCode::kError;
        response.message = error;
        return response;
    }

    int output_token_id = 0;
    if (!engine_.forward_hidden_to_token(input_f16,
                                         seq,
                                         request.context.route.pos_base,
                                         output_token_id,
                                         &error)) {
        response.status = distributed::StatusCode::kError;
        response.message = error.empty() ? "hidden_to_token failed" : error;
        return response;
    }

    response.status = distributed::StatusCode::kOk;
    response.output_token_id = output_token_id;
    return response;
}

void WorkerService::log_request_summary(const ClientEndpoint& client,
                                        const char* command_name,
                                        const distributed::RequestContext& context,
                                        distributed::StatusCode status,
                                        double elapsed_ms,
                                        const std::string& extra) const {
    // 日志字段保持扁平，便于后续直接 grep 或接入更正式的日志采集。
    std::fprintf(stderr,
                 "[WorkerService] client=%s:%d command=%s session=%s request=%llu "
                 "trace=%s stage=%d hop=%d status=%s elapsed_ms=%.2f %s\n",
                 client.ip.empty() ? "unknown" : client.ip.c_str(),
                 client.port,
                 command_name,
                 context.session_id.empty() ? "-" : context.session_id.c_str(),
                 static_cast<unsigned long long>(context.request_id),
                 context.trace_id.empty() ? "-" : context.trace_id.c_str(),
                 context.route.stage_id,
                 context.route.hop_index,
                 status_to_cstr(status),
                 elapsed_ms,
                 extra.empty() ? "" : extra.c_str());
}

std::string WorkerService::handle_request(const std::string& request,
                                          const ClientEndpoint& client) {
    using Clock = std::chrono::steady_clock;
    const auto start_time = Clock::now();

    if (!loaded_) {
        distributed::RequestContext context;
        const std::string response = distributed::serialize_error_response(
            distributed::RpcCommand::kGenerateTokens,
            context,
            distributed::StatusCode::kError,
            "model-not-loaded");
        log_request_summary(client,
                            "GENERATE_TOKENS",
                            context,
                            distributed::StatusCode::kError,
                            std::chrono::duration<double, std::milli>(Clock::now() - start_time).count(),
                            "message=model-not-loaded");
        return response;
    }

    if (distributed::is_ping_payload(request)) {
        distributed::RequestContext context;
        log_request_summary(client,
                            "PING",
                            context,
                            distributed::StatusCode::kOk,
                            std::chrono::duration<double, std::milli>(Clock::now() - start_time).count(),
                            "message=pong");
        return "PONG";
    }

    if (distributed::is_reset_cache_payload(request)) {
        engine_.reset();
        active_session_id_.clear();
        cached_prompt_ids_.clear();
        session_caches_.clear();
        distributed::RequestContext context;
        log_request_summary(client,
                            "RESET_CACHE",
                            context,
                            distributed::StatusCode::kOk,
                            std::chrono::duration<double, std::milli>(Clock::now() - start_time).count(),
                            "message=cache-reset");
        return "OK";
    }

    distributed::GenerateTokensRequest generate_request;
    if (distributed::deserialize_generate_request(request, generate_request)) {
        const auto response = handle_generate_tokens(generate_request);
        std::ostringstream extra;
        const float decode_tok_s =
            response.decode_ms > 0.0f
                ? response.decode_tokens / (response.decode_ms / 1000.0f)
                : 0.0f;
        extra << make_request_brief(generate_request)
              << " output_tokens=" << response.output_token_ids.size()
              << " prefill_ms=" << response.prefill_ms
              << " decode_ms=" << response.decode_ms
              << " decode_tok_s=" << decode_tok_s
              << " message=" << (response.message.empty() ? "-" : response.message);
        log_request_summary(client,
                            "GENERATE_TOKENS",
                            response.context,
                            response.status,
                            std::chrono::duration<double, std::milli>(Clock::now() - start_time).count(),
                            extra.str());
        return distributed::serialize_generate_response(response);
    }

    distributed::TokensToHiddenRequest head_request;
    if (distributed::deserialize_tokens_to_hidden_request(request, head_request)) {
        const auto response = handle_tokens_to_hidden(head_request);
        log_request_summary(client,
                            "TOKENS_TO_HIDDEN",
                            response.context,
                            response.status,
                            std::chrono::duration<double, std::milli>(Clock::now() - start_time).count(),
                            response.status == distributed::StatusCode::kOk
                                ? "input_tokens=" + std::to_string(head_request.input_token_ids.size())
                                : response.message);
        return distributed::serialize_tokens_to_hidden_response(response);
    }

    distributed::StageForwardRequest stage_request;
    if (distributed::deserialize_stage_request(request, stage_request)) {
        const auto response = handle_stage_forward(stage_request);
        std::ostringstream extra;
        extra << make_stage_brief(stage_request)
              << " output_bytes=" << response.output_tensor.bytes.size()
              << " message=" << (response.message.empty() ? "-" : response.message);
        log_request_summary(client,
                            "FORWARD_STAGE",
                            response.context,
                            response.status,
                            std::chrono::duration<double, std::milli>(Clock::now() - start_time).count(),
                            extra.str());
        return distributed::serialize_stage_response(response);
    }

    distributed::HiddenToTokenRequest tail_request;
    if (distributed::deserialize_hidden_to_token_request(request, tail_request)) {
        const auto response = handle_hidden_to_token(tail_request);
        log_request_summary(client,
                            "HIDDEN_TO_TOKEN",
                            response.context,
                            response.status,
                            std::chrono::duration<double, std::milli>(Clock::now() - start_time).count(),
                            response.status == distributed::StatusCode::kOk
                                ? "output_token_id=" + std::to_string(response.output_token_id)
                                : response.message);
        return distributed::serialize_hidden_to_token_response(response);
    }

    distributed::RequestContext context;
    const std::string response = distributed::serialize_error_response(
        distributed::RpcCommand::kGenerateTokens,
        context,
        distributed::StatusCode::kError,
        "invalid-or-unsupported-request");
    log_request_summary(client,
                        "UNKNOWN",
                        context,
                        distributed::StatusCode::kError,
                        std::chrono::duration<double, std::milli>(Clock::now() - start_time).count(),
                        "message=invalid-or-unsupported-request");
    return response;
}
