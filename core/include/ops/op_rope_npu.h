#pragma once

#include <cstdint>
#include <memory>

// ============================================================
// op_rope_npu: decode RoPE 的 NPU 实验实现
//
// 把每个 head 的旋转写成 q_rot = q · R_m：
//   R_m 是 [head_dim, head_dim] 的分块旋转矩阵，
//   每个 (i, i+half) 对是 [[cos, sin], [-sin, cos]]。
//   R_m 只与位置有关，同一 token 的所有层共享。
//
// 约定：
//   q : [n_heads, head_dim]    FP32，原地旋转
//   k : [n_kv_heads, head_dim] FP32，原地旋转
//   cos_row / sin_row : [head_dim/2] FP32
//
// 返回 false 表示不支持/执行失败，调用方回落 CPU。
// 默认关闭，RKLLM_ROPE_NPU=1 才启用。
// ============================================================

class IRopeDecodeNpu {
public:
    virtual ~IRopeDecodeNpu() = default;

    virtual bool forward(float* q, float* k,
                         const float* cos_row,
                         const float* sin_row,
                         int pos,
                         int n_heads,
                         int n_kv_heads,
                         int head_dim) = 0;

    virtual void destroy() = 0;
};

// 板端返回实现；PC 构建返回 nullptr。
std::unique_ptr<IRopeDecodeNpu> make_rope_decode_npu();
