#pragma once

#include "backend/backend_type.h"

#include <string>

// ComputeDevice 是 BackendKind 的兼容别名；PC 侧只使用 kCpu / kGpu / kAuto。
// 设备解析（auto -> GPU/CPU、GPU 不可用时回退）仍然留在 PC 外壳里。

struct DeviceConfig {
    ComputeDevice requested = ComputeDevice::kCpu;
    ComputeDevice resolved = ComputeDevice::kCpu;
    bool used_fallback = false;
};

ComputeDevice parse_compute_device(const std::string& text);
const char* compute_device_name(ComputeDevice device);
bool is_gpu_available();
DeviceConfig resolve_device_config(ComputeDevice requested);
