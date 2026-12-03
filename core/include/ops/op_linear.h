#pragma once

#include "backend/backend_type.h"

#include <cstdint>
#include <memory>

// ============================================================
// op_linear: Linear 算子抽象接口
//
// 模型里所有线性变换统一通过 ILinearOp 调用，具体后端在各自外壳的
// backend/ 下实现：
//   - NPU 自动规划（根据矩阵规模选择单核或分片）
//   - CPU / GPU 后端
//
// 约定：
//   - 权重格式为 [K, N] 的 FP16，即原 PyTorch 权重的转置结果
//   - A : [M, K] FP16
//   - C : [M, N] FP16
//   - M 可变，后端需自行处理（可能内部重建 buffer）
// ============================================================

class ILinearOp {
public:
    virtual ~ILinearOp() = default;

    virtual bool init(int K, int N, const uint16_t* weight_kn) = 0;
    virtual bool forward(const uint16_t* input_f16, int M, uint16_t* output_f16) = 0;

    // 可选快路径：输出直接累加到 accum[M*N] FP32。
    virtual bool forward_accumulate(const uint16_t* input_f16, int M, float* accum_f32) {
        (void)input_f16;
        (void)M;
        (void)accum_f32;
        return false;
    }

    // 可选快路径：FP32 输入直接写入后端 A buffer，再累加输出。
    virtual bool forward_f32_accumulate(const float* input_f32, int M, float* accum_f32) {
        (void)input_f32;
        (void)M;
        (void)accum_f32;
        return false;
    }

    // 默认只承诺 M=1；支持批量的后端应覆盖此方法。
    virtual bool supports_batch(int M) const {
        return M == 1;
    }

    // 可选快路径：M=1 时直接返回 argmax，避免 lm_head 大输出拼接。
    virtual bool forward_argmax(const uint16_t* input_f16, int M,
                                int* argmax_id, uint16_t* argmax_value = nullptr) {
        (void)input_f16;
        (void)M;
        (void)argmax_id;
        (void)argmax_value;
        return false;
    }

    virtual void destroy() = 0;
};

// 工厂由各外壳实现（板端 / PC 的 op_linear.cpp）。
// layer_idx/role 仅供板端量化筛选使用，PC 可忽略。
std::unique_ptr<ILinearOp> make_linear(BackendKind backend,
                                       int layer_idx = -1,
                                       const char* role = nullptr);
