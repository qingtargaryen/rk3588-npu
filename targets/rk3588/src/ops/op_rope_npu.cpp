// ============================================================
// op_rope_npu (RK3588): 用 rknn_matmul 做 decode RoPE 的实验实现
//
// q_rot = q · R_m，R_m 是 [head_dim, head_dim] 的分块旋转矩阵：
//   对每个 i < head_dim/2：
//     R[i, i]       =  cos_i
//     R[i, i+half]  =  sin_i
//     R[i+half, i]  = -sin_i
//     R[i+half,i+half]= cos_i
// 这正好等价于 CPU 的：
//   v[i]      = v0*cos - v1*sin
//   v[i+half] = v0*sin + v1*cos
//
// B 用 native layout，同一位置的所有层共享；只有位置变化时才重建 R_m。
// 默认关闭，RKLLM_ROPE_NPU=1 才启用。
// ============================================================

#include "ops/op_rope_npu.h"
#include "core/half.h"
#include "rknn_matmul_api.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

bool rope_enabled_by_env() {
    const char* v = std::getenv("RKLLM_ROPE_NPU");
    if (!v || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "npu") == 0 || std::strcmp(v, "true") == 0;
}

inline size_t native_index(int k, int n, int K) {
    return (((size_t)(n / 16) * (K / 32) + (k / 32)) * 16 +
            (n % 16)) * 32 + (k % 32);
}

class NpuRopeDecode : public IRopeDecodeNpu {
public:
    ~NpuRopeDecode() override { destroy(); }

    bool forward(float* q, float* k,
                 const float* cos_row, const float* sin_row,
                 int pos,
                 int n_heads, int n_kv_heads, int head_dim) override {
        if (disabled_) return false;
        if (!q || !k || !cos_row || !sin_row) return false;
        if (n_heads <= 0 || n_kv_heads <= 0 || n_kv_heads > n_heads) return false;
        if (head_dim <= 0 || (head_dim & 1) != 0) return false;
        if ((head_dim & 31) != 0) return false;  // native B: K/N 是 head_dim

        if (!ensure(n_heads, head_dim)) {
            disabled_ = true;
            return false;
        }

        // ---------- 位置变化时重建 R_m（f16 native layout） ----------
        if (pos != last_pos_) {
            const int half = head_dim / 2;
            std::fill(r_host_.begin(), r_host_.end(), 0);
            for (int i = 0; i < half; ++i) {
                const float c = cos_row[i];
                const float s = sin_row[i];
                r_host_[native_index(i, i, head_dim)] = f32_to_f16(c);
                r_host_[native_index(i, i + half, head_dim)] = f32_to_f16(s);
                r_host_[native_index(i + half, i, head_dim)] = f32_to_f16(-s);
                r_host_[native_index(i + half, i + half, head_dim)] = f32_to_f16(c);
            }
            std::memcpy(B->virt_addr, r_host_.data(),
                        (size_t)head_dim * head_dim * sizeof(uint16_t));
            last_pos_ = pos;
        }

        // 其他 context 可能改写了当前 B 绑定；每次 run 前重绑 B。
        if (rknn_matmul_set_io_mem(ctx_, B, &attr.B) < 0) {
            disabled_ = true;
            return false;
        }

        // ---------- Q ----------
        q16_.resize((size_t)n_heads * head_dim);
        for (size_t i = 0; i < q16_.size(); ++i) q16_[i] = f32_to_f16(q[i]);
        std::memcpy(A->virt_addr, q16_.data(),
                    q16_.size() * sizeof(uint16_t));
        if (rknn_matmul_run(ctx_) < 0) {
            disabled_ = true;
            return false;
        }
        {
            const uint16_t* C = reinterpret_cast<const uint16_t*>(C_mem->virt_addr);
            for (size_t i = 0; i < q16_.size(); ++i) q[i] = f16_to_f32(C[i]);
        }

        // ---------- K（放进 A 的前 n_kv_heads 行，其余补 0） ----------
        k16_.assign((size_t)n_heads * head_dim, 0);
        for (size_t i = 0; i < (size_t)n_kv_heads * head_dim; ++i) {
            k16_[i] = f32_to_f16(k[i]);
        }
        std::memcpy(A->virt_addr, k16_.data(),
                    k16_.size() * sizeof(uint16_t));
        if (rknn_matmul_run(ctx_) < 0) {
            disabled_ = true;
            return false;
        }
        {
            const uint16_t* C = reinterpret_cast<const uint16_t*>(C_mem->virt_addr);
            for (size_t i = 0; i < (size_t)n_kv_heads * head_dim; ++i) {
                k[i] = f16_to_f32(C[i]);
            }
        }
        return true;
    }

    void destroy() override {
        if (ctx_) {
            if (A) rknn_destroy_mem(ctx_, A);
            if (B) rknn_destroy_mem(ctx_, B);
            if (C_mem) rknn_destroy_mem(ctx_, C_mem);
            rknn_matmul_destroy(ctx_);
        }
        ctx_ = 0;
        A = B = C_mem = nullptr;
        last_pos_ = -1;
        M_ = K_ = 0;
        disabled_ = false;
    }

private:
    bool ensure(int n_heads, int head_dim) {
        if (ctx_ && n_heads == M_ && head_dim == K_) return true;
        destroy();

        rknn_matmul_info info{};
        info.M = n_heads;
        info.K = head_dim;
        info.N = head_dim;
        info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT16;
        info.B_layout = 1;
        info.AC_layout = 0;
        info.B_quant_type = 0;
        info.AC_quant_type = 0;
        if (rknn_matmul_create(&ctx_, &info, &attr) < 0) {
            std::fprintf(stderr, "[rope-npu] create failed M=%d K=%d N=%d\n",
                         n_heads, head_dim, head_dim);
            ctx_ = 0;
            return false;
        }
        // 先 B，再 A/C
        B = rknn_create_mem(ctx_, attr.B.size);
        if (!B) { destroy(); return false; }
        std::memset(B->virt_addr, 0, attr.B.size);
        if (rknn_matmul_set_io_mem(ctx_, B, &attr.B) < 0) {
            destroy();
            return false;
        }
        A = rknn_create_mem(ctx_, attr.A.size);
        C_mem = rknn_create_mem(ctx_, attr.C.size);
        if (!A || !C_mem) { destroy(); return false; }
        if (rknn_matmul_set_io_mem(ctx_, A, &attr.A) < 0 ||
            rknn_matmul_set_io_mem(ctx_, C_mem, &attr.C) < 0) {
            destroy();
            return false;
        }
        r_host_.assign((size_t)head_dim * head_dim, 0);
        M_ = n_heads;
        K_ = head_dim;
        last_pos_ = -1;
        std::printf("[rope-npu] enabled M=%d K=%d N=%d\n",
                    n_heads, head_dim, head_dim);
        return true;
    }

    rknn_matmul_ctx    ctx_ = 0;
    rknn_matmul_info   info_{};
    rknn_matmul_io_attr attr{};
    rknn_tensor_mem*   A = nullptr;
    rknn_tensor_mem*   B = nullptr;
    rknn_tensor_mem*   C_mem = nullptr;
    std::vector<uint16_t> r_host_;
    std::vector<uint16_t> q16_;
    std::vector<uint16_t> k16_;
    int M_ = 0;
    int K_ = 0;
    int last_pos_ = -1;
    bool disabled_ = false;
};

}  // namespace

std::unique_ptr<IRopeDecodeNpu> make_rope_decode_npu() {
    if (!rope_enabled_by_env()) return nullptr;
    return std::unique_ptr<IRopeDecodeNpu>(new NpuRopeDecode());
}
