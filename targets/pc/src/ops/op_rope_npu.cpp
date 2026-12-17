#include "ops/op_rope_npu.h"

// PC 构建没有 RK3588 NPU；模型会自动回落到 CPU RoPE。
std::unique_ptr<IRopeDecodeNpu> make_rope_decode_npu() {
    return nullptr;
}
