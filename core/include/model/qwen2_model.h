#pragma once
#include "api/generation_config.h"
#include "core/model_config.h"
#include "model/transformer_layer.h"
#include "model/kv_cache.h"
#include "ops/op_linear.h"
#include "ops/op_attention_npu.h"
#include "ops/op_rope_npu.h"
#include "ops/op_qkv_rope_rknn.h"

#ifdef WORKER_PC_ENABLE_CUDA
#include "backend/gpu_kv_cache.h"
#endif

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// ============================================================
// Qwen2Model: 板端与 PC 共用的模型组织层
//
// - 从 safetensors 加载权重、分配 KV Cache
// - 提供 generate / 三段式 forward / 采样 / KV 快照
// - 线性层通过 BackendKind 选择 NPU / CPU / GPU 后端
// - GPU KV 只在 PC 构建且启用 CUDA 时存在
// ============================================================

class Qwen2Model {
public:
    struct KvState {
        KVCache::State kv_cache;
    };

    struct PartitionConfig {
        int layer_begin = 0;
        int layer_end = -1;  // <0 means [layer_begin, num_hidden_layers)
        bool include_embedding = true;
        bool include_final_norm_and_head = true;
    };

    Qwen2Model();
    ~Qwen2Model();

    Qwen2Model(const Qwen2Model&) = delete;
    Qwen2Model& operator=(const Qwen2Model&) = delete;

    // 默认 NPU 是板端行为；PC 调用方应显式传 kCpu / kGpu。
    bool load(const std::string& model_dir,
              BackendKind backend = BackendKind::kNpu);
    bool load(const std::string& model_dir,
              BackendKind backend,
              const PartitionConfig& partition);
    // config 来自 model_dir/config.json（由上层 Python 解析后传入）。
    bool load(const std::string& model_dir,
              BackendKind backend,
              const PartitionConfig& partition,
              const Qwen2Config& config);

    void destroy();

    void reset_kv_cache();
    KvState snapshot_kv_state() const;
    bool restore_kv_state(const KvState& state);

    int forward_next_token(const std::vector<int>& tokens);
    bool forward_tokens_to_hidden(const std::vector<int>& tokens,
                                  std::vector<uint16_t>& output_f16);
    bool forward_hidden_states(const uint16_t* input_f16,
                               int seq,
                               int pos_base,
                               std::vector<uint16_t>& output_f16);
    bool forward_hidden_to_token(const uint16_t* input_f16,
                                 int seq,
                                 int pos_base,
                                 int& output_token_id);
    bool forward_hidden_to_token_sampled(const uint16_t* input_f16,
                                         int seq,
                                         int pos_base,
                                         const SamplingParams& params,
                                         int& output_token_id);

    bool can_generate_tokens() const {
        return partition_.include_embedding && partition_.include_final_norm_and_head;
    }
    bool can_tokens_to_hidden() const {
        return partition_.include_embedding && !layers_.empty();
    }
    bool can_hidden_to_token() const {
        return !layers_.empty() && partition_.include_final_norm_and_head;
    }
    bool can_forward_hidden() const { return !layers_.empty(); }

    const Qwen2Config& config() const { return config_; }

private:
    struct ForwardScratch {
        std::vector<float> hidden;
        std::vector<float> q;
        std::vector<float> k;
        std::vector<float> v;
        std::vector<float> attn_out;
        std::vector<float> last;
        std::vector<uint16_t> npu_in;
        std::vector<uint16_t> npu_out;
        std::vector<uint16_t> qkv_f16;
        std::vector<uint16_t> q_f16;
        std::vector<uint16_t> k_f16;
        std::vector<uint16_t> v_f16;
        std::vector<uint16_t> gate_up_f16;
        std::vector<uint16_t> gate_f16;
        std::vector<uint16_t> up_f16;
        std::vector<uint16_t> ffn_in_f16;
        std::vector<uint16_t> ffn_out_f16;
        std::vector<uint16_t> lm_in;
    };

    int forward_internal(const std::vector<int>& tokens);
    void execute_loaded_layers(float* hidden, int seq, int pos_base);
    void ensure_rope_cache(int required_positions);

    Qwen2Config config_;
    BackendKind backend_ = BackendKind::kNpu;

    std::vector<uint16_t>                           embed_tokens_;  // [vocab, hidden]
    std::vector<std::unique_ptr<TransformerLayer>>  layers_;
    std::vector<float>                              norm_weight_;   // [hidden]
    std::unique_ptr<ILinearOp>                      lm_head_;       // [hidden, vocab]
    std::vector<uint16_t>                           lm_logits_f16_; // 采样路径的完整词表输出
    std::vector<float>                              lm_logits_f32_;

    KVCache kv_cache_;
    // decode attention 的 NPU 加速（仅板端；PC 工厂返回 nullptr）。
    // native K/V 缓存由 op 内部按层维护，这里只保存容量上限。
    std::unique_ptr<IAttentionDecodeNpu> attn_npu_;
    int attn_npu_cap_ = 0;
    // decode RoPE 的 NPU 实验路径（默认关闭，RKLLM_ROPE_NPU=1 启用）
    std::unique_ptr<IRopeDecodeNpu> rope_npu_;
    // decode QKV+bias+RoPE 的 RKNN 编译子图（默认关闭，RKLLM_QKV_ROPE_RKNN=1 启用）
    std::vector<std::unique_ptr<IQkvRopeRknn>> qkv_rope_rknn_;
#ifdef WORKER_PC_ENABLE_CUDA
    GpuKvCache gpu_kv_cache_;
#endif
    ForwardScratch scratch_;
    PartitionConfig partition_;
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;
    int rope_cached_positions_ = 0;
    int rope_cached_head_dim_ = 0;
    float rope_cached_theta_ = 0.0f;
};
