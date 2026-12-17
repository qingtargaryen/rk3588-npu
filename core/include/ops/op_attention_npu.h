#pragma once

#include "core/half.h"

#include <cstddef>
#include <cstdint>
#include <memory>

// ============================================================
// op_attention_npu: NPU 加速的 decode attention（seq == 1）
//
// 只负责 decode：q 只有当前 token，K/V 是完整历史 cache。
// prefill（seq > 1）仍走 CPU op_attention。
//
// 实现要点（方案 A）：
//   - K/V 在 op 内部按 rknn_matmul 的 B native layout 维护一份缓存；
//     每 token 只做增量写入，而不是整块 normal->native 转换。
//   - RK3588 f16 B native layout: (N/16, K/32, 16, 32)
//       index(k,n) = ((n/16)*(K/32) + (k/32))*16*32 + (n%16)*32 + (k%32)
//   - 只有 B 需要每次 run 前 set_io_mem；A/C 绑定持久。
//
// 约定：
//   q       : [n_heads * head_dim] FP32（已含 RoPE）
//   k_cache : [total_len, n_kv_heads * head_dim] FP16（normal layout）
//   v_cache : [total_len, n_kv_heads * head_dim] FP16（normal layout）
//   out     : [n_heads * head_dim] FP32
//   layer_key: 层标识，用于区分每层自己的 native K/V 缓存
//
// 返回 false 表示当前形状/长度不支持或执行失败，调用方回落 CPU。
// ============================================================

class IAttentionDecodeNpu {
public:
    virtual ~IAttentionDecodeNpu() = default;

    virtual bool forward(const float*    q,
                         const uint16_t* k_cache,
                         const uint16_t* v_cache,
                         int             layer_key,
                         int             cap_t,
                         float*          out,
                         int             total_len,
                         int             n_heads,
                         int             n_kv_heads,
                         int             head_dim) = 0;

    // 请求重置 / KV 快照恢复后调用，丢弃每层的 native 缓存。
    virtual void reset() = 0;

    virtual void destroy() = 0;
};

// 板端返回实现；PC 构建返回 nullptr。
std::unique_ptr<IAttentionDecodeNpu> make_attention_decode_npu();
