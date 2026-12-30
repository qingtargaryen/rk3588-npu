#pragma once
#include <cstdint>
#include <memory>
#include <string>

// ============================================================
// op_qkv_rope_rknn: decode（seq == 1）的 QKV 投影 + bias + RoPE 编译子图
//
// 用 RKNN-Toolkit2 把单层下面这段计算离线编译成 .rknn：
//   qkv = x · W_qkv + b_qkv   ([1, hidden] → [1, hidden + 2*kv_dim])
//   拆出 q / k / v，对 q、k 做 RoPE（cos/sin 为当前位置的旋转表）
// 运行时一次 rknn_run 完成，替代现有的
//   rknn_matmul(qkv_proj) + CPU(bias) + CPU(RoPE)
//
// 约定（形状固定，隐藏层/头数由模型决定，在初始化时从 .rknn 查询）：
//   x_f16   : [hidden] FP16（RMSNorm 输出）
//   cos_row : [head_dim/2] FP32
//   sin_row : [head_dim/2] FP32
//   q_out   : [hidden]  FP32（已加 bias + RoPE）
//   k_out   : [kv_dim]  FP32（已加 bias + RoPE）
//   v_out   : [kv_dim]  FP32（已加 bias）
//
// 实现由各平台提供：板端返回 RKNN 实现，PC 返回 nullptr（自动回落原路径）。
// 默认关闭，RKLLM_QKV_ROPE_RKNN=1 才启用。
// ============================================================

class IQkvRopeRknn {
public:
    virtual ~IQkvRopeRknn() = default;

    virtual bool forward(const uint16_t* x_f16,
                         const float* cos_row,
                         const float* sin_row,
                         float* q_out,
                         float* k_out,
                         float* v_out) = 0;

    virtual void destroy() = 0;
};

std::unique_ptr<IQkvRopeRknn> make_qkv_rope_rknn(const std::string& model_path);
