#pragma once

// 统一的线性层后端类型。
// - 板端：kNpu / kNpuSingle / kNpuSharded / kCpu
// - PC：kCpu / kGpu / kAuto
// Auto 的解析由各外壳负责（板端按矩阵规模，PC 按 GPU 可用性）。
enum class BackendKind {
    kAuto = 0,
    kCpu,
    kGpu,
    kNpu,
    kNpuSingle,
    kNpuSharded,

    // 兼容板端旧枚举名，迁移完成后可删除。
    CPU = kCpu,
    NPU = kNpu,
    NPU_SINGLE = kNpuSingle,
    NPU_SHARDED = kNpuSharded,
};

// 过渡期别名：让现有外壳与 binding 无需一次性改名。
using LinearBackend = BackendKind;
using ComputeDevice = BackendKind;
