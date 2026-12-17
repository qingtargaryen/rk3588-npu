#include "ops/op_attention_npu.h"

// PC 构建没有 RK3588 NPU；模型会自动回落到 CPU attention。
std::unique_ptr<IAttentionDecodeNpu> make_attention_decode_npu() {
    return nullptr;
}
