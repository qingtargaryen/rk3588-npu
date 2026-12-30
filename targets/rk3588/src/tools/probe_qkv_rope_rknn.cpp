// ============================================================
// probe_qkv_rope_rknn: 验证 QKV+bias+RoPE 的 RKNN 编译子图
//
// 用法：
//   ./probe_qkv_rope_rknn <model_dir> <layer> <layer_x.rknn> [iters]
//
// 做的事：
//   1. 从 model.safetensors 读该层 q/k/v 权重与 bias，算 CPU 参考输出
//      （FP16 权重转 FP32，按 x·W+bias 然后 q/k 做 RoPE）；
//   2. 用 RKLLM_QKV_ROPE_RKNN=1 的方式加载 .rknn 并 forward；
//   3. 打印 q/k/v 的 max_abs/mean_abs 误差和 RKNN forward 单次耗时。
// ============================================================

#include "core/half.h"
#include "model/weight_loader.h"
#include "ops/op_qkv_rope_rknn.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/time.h>
#include <vector>

namespace {

int64_t now_us() {
    timeval tv{};
    gettimeofday(&tv, nullptr);
    return (int64_t)tv.tv_sec * 1000000LL + tv.tv_usec;
}

void print_diff(const char* name, const std::vector<float>& ref,
                const std::vector<float>& got) {
    float max_abs = 0.0f;
    double sum_abs = 0.0;
    size_t n = ref.size() < got.size() ? ref.size() : got.size();
    for (size_t i = 0; i < n; ++i) {
        float d = std::fabs(ref[i] - got[i]);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
    }
    std::printf("  %-4s n=%zu max_abs=%.6g mean_abs=%.6g\n",
                name, n, max_abs, n ? sum_abs / (double)n : 0.0);
    std::printf("       ref[0..3]=%.5f %.5f %.5f %.5f\n",
                ref.empty() ? 0.f : ref[0], ref.size() > 1 ? ref[1] : 0.f,
                ref.size() > 2 ? ref[2] : 0.f, ref.size() > 3 ? ref[3] : 0.f);
    std::printf("       got[0..3]=%.5f %.5f %.5f %.5f\n",
                got.empty() ? 0.f : got[0], got.size() > 1 ? got[1] : 0.f,
                got.size() > 2 ? got[2] : 0.f, got.size() > 3 ? got[3] : 0.f);
}

void linear_cpu(const std::vector<uint16_t>& w_oi,   // [out, in] FP16
                const std::vector<float>& bias,
                const std::vector<float>& x,
                int out_dim, int in_dim,
                std::vector<float>& y) {
    y.assign((size_t)out_dim, 0.0f);
    for (int o = 0; o < out_dim; ++o) {
        const uint16_t* row = w_oi.data() + (size_t)o * in_dim;
        float acc = bias.empty() ? 0.0f : bias[o];
        for (int i = 0; i < in_dim; ++i) {
            acc += f16_to_f32(row[i]) * x[i];
        }
        y[o] = acc;
    }
}

void rope_cpu(std::vector<float>& v, int n_heads, int head_dim,
              const std::vector<float>& cos_row,
              const std::vector<float>& sin_row) {
    const int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* p = v.data() + (size_t)h * head_dim;
        for (int i = 0; i < half; ++i) {
            float v0 = p[i];
            float v1 = p[i + half];
            p[i]        = v0 * cos_row[i] - v1 * sin_row[i];
            p[i + half] = v0 * sin_row[i] + v1 * cos_row[i];
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <model_dir> <layer> <layer.rknn> [iters]\n", argv[0]);
        return 1;
    }
    const std::string model_dir = argv[1];
    const int layer = std::atoi(argv[2]);
    const std::string rknn_path = argv[3];
    const int iters = argc >= 5 ? std::atoi(argv[4]) : 100;

    const std::string sf_path = model_dir + "/model.safetensors";
    TensorMap meta;
    try {
        meta = load_safetensors_meta(sf_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "load meta failed: %s\n", e.what());
        return 1;
    }

    const int H = 2048, kvd = 256, n_heads = 16, n_kv = 2, head_dim = 128, half = 64;
    const std::string pfx = "model.layers." + std::to_string(layer) + ".";
    auto w_q = load_tensor_f16(sf_path, meta.at(pfx + "self_attn.q_proj.weight"));
    auto w_k = load_tensor_f16(sf_path, meta.at(pfx + "self_attn.k_proj.weight"));
    auto w_v = load_tensor_f16(sf_path, meta.at(pfx + "self_attn.v_proj.weight"));
    auto b_q = load_tensor_f32(sf_path, meta.at(pfx + "self_attn.q_proj.bias"));
    auto b_k = load_tensor_f32(sf_path, meta.at(pfx + "self_attn.k_proj.bias"));
    auto b_v = load_tensor_f32(sf_path, meta.at(pfx + "self_attn.v_proj.bias"));

    // 确定性伪随机输入 x、cos/sin
    std::vector<uint16_t> x_f16(H);
    std::vector<float> x_f32(H);
    for (int i = 0; i < H; ++i) {
        float v = std::sin((float)i * 0.013f + 0.37f) * 0.75f;
        x_f32[i] = v;
        x_f16[i] = f32_to_f16(v);
    }
    const int pos = 123;
    const float theta = 1000000.0f;
    std::vector<float> cos_row(half), sin_row(half);
    for (int i = 0; i < half; ++i) {
        const float freq = 1.0f / std::pow(theta, (float)(2 * i) / (float)head_dim);
        const float angle = (float)pos * freq;
        cos_row[i] = std::cos(angle);
        sin_row[i] = std::sin(angle);
    }

    // CPU 参考（用反量化回 f32 的输入，和实际 RKNN 输入一致）
    std::vector<float> x_ref(H);
    for (int i = 0; i < H; ++i) x_ref[i] = f16_to_f32(x_f16[i]);
    std::vector<float> q_ref, k_ref, v_ref;
    linear_cpu(w_q, b_q, x_ref, H, H, q_ref);
    linear_cpu(w_k, b_k, x_ref, kvd, H, k_ref);
    linear_cpu(w_v, b_v, x_ref, kvd, H, v_ref);
    rope_cpu(q_ref, n_heads, head_dim, cos_row, sin_row);
    rope_cpu(k_ref, n_kv, head_dim, cos_row, sin_row);

    setenv("RKLLM_QKV_ROPE_RKNN", "1", 1);
    auto op = make_qkv_rope_rknn(rknn_path);
    if (!op) {
        std::fprintf(stderr, "make_qkv_rope_rknn failed (check .rknn / runtime version)\n");
        return 1;
    }

    std::vector<float> q_got(H), k_got(kvd), v_got(kvd);
    if (!op->forward(x_f16.data(), cos_row.data(), sin_row.data(),
                     q_got.data(), k_got.data(), v_got.data())) {
        std::fprintf(stderr, "forward failed\n");
        return 1;
    }

    std::printf("layer=%d pos=%d rknn=%s\n", layer, pos, rknn_path.c_str());
    print_diff("q", q_ref, q_got);
    print_diff("k", k_ref, k_got);
    print_diff("v", v_ref, v_got);

    // 性能：先热身，再测平均
    for (int i = 0; i < 5; ++i) {
        op->forward(x_f16.data(), cos_row.data(), sin_row.data(),
                    q_got.data(), k_got.data(), v_got.data());
    }
    const int64_t t0 = now_us();
    for (int i = 0; i < iters; ++i) {
        op->forward(x_f16.data(), cos_row.data(), sin_row.data(),
                    q_got.data(), k_got.data(), v_got.data());
    }
    const double avg_us = (double)(now_us() - t0) / (double)iters;
    std::printf("rknn qkv+bias+rope forward: avg=%.2f us/layer (iters=%d)\n",
                avg_us, iters);
    op->destroy();
    return 0;
}
