#include "ops/op_qkv_rope_rknn.h"

// PC 构建没有 RK3588 NPU；模型会自动回落到原有 qkv + CPU RoPE 路径。
std::unique_ptr<IQkvRopeRknn> make_qkv_rope_rknn(const std::string&) {
    return nullptr;
}
