#pragma once
#include "api/generation_config.h"
#include "model/qwen2_model.h"
#include "ops/op_linear.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

// ============================================================
// LLMEngine: 板端与 PC 共用的上层推理引擎（token id in/out）
//
// 包装模型 + KV Cache + 采样 + 生成循环；不涉及文字 tokenization。
// 设备策略在 PC 侧外壳（CLI / binding）解析后，以 BackendKind 传入。
// ============================================================

using TokenCallback = std::function<void(int step, int id, float elapsed_ms)>;

class LLMEngine {
public:
    using PartitionConfig = Qwen2Model::PartitionConfig;
    using KvState = Qwen2Model::KvState;

    LLMEngine();
    ~LLMEngine();

    LLMEngine(const LLMEngine&) = delete;
    LLMEngine& operator=(const LLMEngine&) = delete;

    // 默认 NPU 是板端行为；PC 调用方应显式传 kCpu / kGpu。
    bool load(const std::string& model_dir,
              BackendKind backend = BackendKind::kNpu);
    bool load(const std::string& model_dir,
              BackendKind backend,
              const PartitionConfig& partition);
    bool load(const std::string& model_dir,
              BackendKind backend,
              const PartitionConfig& partition,
              const Qwen2Config& config);

    void destroy();
    void reset();
    KvState snapshot_kv_state() const;
    bool restore_kv_state(const KvState& state);

    GenerationResult generate(
        const std::vector<int>& input_ids,
        const GenerationConfig& cfg,
        TokenCallback on_token = nullptr);

    bool forward_tokens_to_hidden(const std::vector<int>& input_ids,
                                  std::vector<uint16_t>& output_f16,
                                  std::string* error = nullptr);
    bool forward_hidden_states(const std::vector<uint16_t>& input_f16,
                               int seq,
                               int pos_base,
                               std::vector<uint16_t>& output_f16,
                               std::string* error = nullptr);
    bool forward_hidden_to_token(const std::vector<uint16_t>& input_f16,
                                 int seq,
                                 int pos_base,
                                 int& output_token_id,
                                 std::string* error = nullptr);
    bool forward_hidden_to_token_sampled(const std::vector<uint16_t>& input_f16,
                                         int seq,
                                         int pos_base,
                                         const SamplingParams& params,
                                         int& output_token_id,
                                         std::string* error = nullptr);
    bool supports_tokens_to_hidden() const { return model_ && model_->can_tokens_to_hidden(); }
    bool supports_token_generation() const { return model_ && model_->can_generate_tokens(); }
    bool supports_stage_forward() const { return model_ && model_->can_forward_hidden(); }
    bool supports_hidden_to_token() const { return model_ && model_->can_hidden_to_token(); }
    int hidden_size() const { return model_ ? model_->config().hidden_size : 0; }

private:
    std::unique_ptr<Qwen2Model> model_;
};
