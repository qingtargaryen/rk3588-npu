// ============================================================
// probe_attention_npu: 测量 attention 的 GEMM 放到 RK3588 NPU 上的代价
//
// 只做微基准，不参与推理。回答：
//   1. QK^T / score@V 在 rknn_matmul 上的 run / 建 context / 更新 B /
//      数据搬运各要多久；
//   2. B 用 native layout（需 rknn_B_normal_layout_to_native_layout）
//      和 normal layout（直接 memcpy）差多少；
//   3. 和 CPU op_attention_decode（同一上下文长度）相比每层差多少。
//
// 形状（3B: 16 q heads / 2 kv heads / head_dim 128，GQA 每组 8 个 q head）：
//   QK^T : A=[8,128] x B=K_g^T[128,seq] -> C=[8,seq]
//   PV   : A=[8,seq] x B=V_g[seq,128]   -> C=[8,128]
// B 每 token 都变，所以路径里必须包含一次 B 更新。
//
// RK3588 对齐约束（实测）：N 必须是 16 的倍数，K 必须是 32 的倍数。
// 因此真实实现需要把 seq 分别 pad 到 16/32 的倍数。
//
// 每层按 2 个 kv head 计：2 次 QK + 2 次 PV + CPU softmax。
// ============================================================

#include "core/half.h"
#include "ops/op_attention.h"
#include "ops/op_attention_npu.h"
#include "ops/op_rope_npu.h"
#include "ops/op_softmax.h"
#include "rknn_matmul_api.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <sys/time.h>

namespace {

int64_t probe_now_us() {
    timeval tv{};
    gettimeofday(&tv, nullptr);
    return (int64_t)tv.tv_sec * 1000000 + tv.tv_usec;
}

// 取 3 轮的最小平均值，压掉跑间抖动
template <typename Fn>
double bench_us(Fn&& fn, int iters) {
    double best = 1e18;
    for (int round = 0; round < 3; ++round) {
        for (int i = 0; i < 3; ++i) fn();
        const int64_t t0 = probe_now_us();
        for (int i = 0; i < iters; ++i) fn();
        const double us = (double)(probe_now_us() - t0) / (double)iters;
        best = std::min(best, us);
    }
    return best;
}

void fill_f16(std::vector<uint16_t>& v, int seed) {
    for (size_t i = 0; i < v.size(); ++i) {
        const float x = (float)(((int)(i * 7 + seed * 13) % 31) - 15) * 0.03125f;
        v[i] = f32_to_f16(x);
    }
}

int align_up(int x, int a) { return (x + a - 1) / a * a; }

bool parse_attn_core_mask(rknn_core_mask* out) {
    const char* v = std::getenv("RKLLM_ATTN_NPU_CORE_MASK");
    if (!v || v[0] == '\0' || std::strcmp(v, "auto") == 0 ||
        std::strcmp(v, "0") == 0) {
        return false;
    }
    if (std::strcmp(v, "all") == 0 || std::strcmp(v, "0_1_2") == 0 ||
        std::strcmp(v, "7") == 0) {
        *out = RKNN_NPU_CORE_0_1_2;
        return true;
    }
    if (std::strcmp(v, "0_1") == 0 || std::strcmp(v, "3") == 0) {
        *out = RKNN_NPU_CORE_0_1;
        return true;
    }
    if (std::strcmp(v, "core0") == 0 || std::strcmp(v, "1") == 0) {
        *out = RKNN_NPU_CORE_0;
        return true;
    }
    if (std::strcmp(v, "core1") == 0 || std::strcmp(v, "2") == 0) {
        *out = RKNN_NPU_CORE_1;
        return true;
    }
    if (std::strcmp(v, "core2") == 0 || std::strcmp(v, "4") == 0) {
        *out = RKNN_NPU_CORE_2;
        return true;
    }
    std::fprintf(stderr, "[probe] unknown RKLLM_ATTN_NPU_CORE_MASK=%s, use AUTO\n", v);
    return false;
}

// 一个 f16 matmul context + A/B/C 缓冲
struct NpuMatmul {
    rknn_matmul_ctx    ctx = 0;
    rknn_matmul_info   info{};
    rknn_matmul_io_attr attr{};
    rknn_tensor_mem*   A = nullptr;
    rknn_tensor_mem*   B = nullptr;
    rknn_tensor_mem*   C = nullptr;
    std::vector<uint16_t> a_host;
    std::vector<uint16_t> b_host;
    std::vector<uint16_t> c_host;
    int M = 0, K = 0, N = 0, layout = 1;
    double ctx_create_us = 0.0;
    double setup_us = 0.0;

    bool create(int m, int k, int n, int b_layout) {
        M = m; K = k; N = n; layout = b_layout;
        info = rknn_matmul_info{};
        info.M              = M;
        info.K              = K;
        info.N              = N;
        info.type           = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT16;
        info.B_layout       = layout;  // 1 native / 0 normal
        info.AC_layout      = 0;
        info.B_quant_type   = 0;
        info.AC_quant_type  = 0;

        int64_t t0 = probe_now_us();
        int ret = rknn_matmul_create(&ctx, &info, &attr);
        ctx_create_us = (double)(probe_now_us() - t0);
        if (ret < 0) {
            std::printf("    [npu] create M=%d K=%d N=%d layout=%d failed: %d\n",
                        M, K, N, layout, ret);
            return false;
        }
        rknn_core_mask core_mask = RKNN_NPU_CORE_AUTO;
        if (parse_attn_core_mask(&core_mask)) {
            int cm_ret = rknn_matmul_set_core_mask(ctx, core_mask);
            if (cm_ret < 0) {
                std::printf("    [npu] set_core_mask(%d) failed: %d\n",
                            (int)core_mask, cm_ret);
            }
        }

        t0 = probe_now_us();
        // 顺序：先 B，再 A/C（rknn_matmul 的硬性要求）
        B = rknn_create_mem(ctx, attr.B.size);
        if (!B) {
            std::printf("    [npu] create_mem(B) failed M=%d K=%d N=%d\n", M, K, N);
            return false;
        }
        a_host.assign((size_t)M * K, 0);
        b_host.assign((size_t)K * N, 0);
        c_host.assign((size_t)M * N, 0);
        fill_f16(a_host, M + K + N);
        fill_f16(b_host, K * 3 + N);
        ret = update_b();
        ret |= rknn_matmul_set_io_mem(ctx, B, &attr.B);

        A = rknn_create_mem(ctx, attr.A.size);
        C = rknn_create_mem(ctx, attr.C.size);
        if (!A || !C) {
            std::printf("    [npu] create_mem(A/C) failed M=%d K=%d N=%d\n", M, K, N);
            return false;
        }
        ret |= rknn_matmul_set_io_mem(ctx, A, &attr.A);
        ret |= rknn_matmul_set_io_mem(ctx, C, &attr.C);
        setup_us = (double)(probe_now_us() - t0);
        if (ret < 0) {
            std::printf("    [npu] setup failed M=%d K=%d N=%d layout=%d: %d\n",
                        M, K, N, layout, ret);
            return false;
        }
        return true;
    }

    int update_b() {
        if (layout == 1) {
            return rknn_B_normal_layout_to_native_layout(
                b_host.data(), B->virt_addr, K, N, &info);
        }
        std::memcpy(B->virt_addr, b_host.data(),
                    (size_t)K * N * sizeof(uint16_t));
        return 0;
    }

    void destroy() {
        if (ctx) {
            if (A) rknn_destroy_mem(ctx, A);
            if (B) rknn_destroy_mem(ctx, B);
            if (C) rknn_destroy_mem(ctx, C);
            rknn_matmul_destroy(ctx);
        }
        ctx = 0; A = B = C = nullptr;
    }

    struct Parts { double b_us, setio_us, a_us, run_us, c_us, total_us; };

    Parts measure(int iters) {
        Parts p{};
        const size_t a_bytes = (size_t)M * K * sizeof(uint16_t);
        const size_t c_bytes = (size_t)M * N * sizeof(uint16_t);

        p.setio_us = bench_us([&] {
            rknn_matmul_set_io_mem(ctx, B, &attr.B);
        }, iters);
        p.b_us   = bench_us([&] { update_b(); }, iters);
        p.a_us   = bench_us([&] {
            std::memcpy(A->virt_addr, a_host.data(), a_bytes);
        }, iters);
        p.run_us = bench_us([&] { rknn_matmul_run(ctx); }, iters);
        p.c_us   = bench_us([&] {
            std::memcpy(c_host.data(), C->virt_addr, c_bytes);
        }, iters);
        p.total_us = bench_us([&] {
            update_b();
            std::memcpy(A->virt_addr, a_host.data(), a_bytes);
            rknn_matmul_run(ctx);
            std::memcpy(c_host.data(), C->virt_addr, c_bytes);
        }, iters);
        return p;
    }
};

int iters_for_seq(int seq) {
    if (seq <= 256) return 100;
    if (seq <= 1024) return 40;
    return 15;
}

void print_parts(const char* tag, const NpuMatmul::Parts& p) {
    std::printf("    %-18s setioB=%.1fus B=%.1fus A=%.1fus run=%.1fus "
                "C=%.1fus  sum=%.1fus combined=%.1fus\n",
                tag, p.setio_us, p.b_us, p.a_us, p.run_us, p.c_us,
                p.setio_us + p.b_us + p.a_us + p.run_us + p.c_us, p.total_us);
}

struct CaseResult {
    bool   ok = false;
    double total_us = 0.0;
    double ctx_create_us = 0.0;
};

CaseResult run_case(const char* tag, int M, int K, int N, int layout, int iters) {
    CaseResult r;
    NpuMatmul mm;
    if (!mm.create(M, K, N, layout)) {
        mm.destroy();
        return r;
    }
    const NpuMatmul::Parts p = mm.measure(iters);
    print_parts(tag, p);
    std::printf("    %-18s ctx_create=%.0fus setup=%.0fus (M=%d K=%d N=%d)\n",
                "", mm.ctx_create_us, mm.setup_us, M, K, N);
    r.ok = true;
    r.total_us = p.total_us;
    r.ctx_create_us = mm.ctx_create_us;
    mm.destroy();
    return r;
}

void run_one_seq(int seq) {
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 2;
    constexpr int kHeadDim = 128;
    constexpr int kHidden = kHeads * kHeadDim;
    constexpr int kKvDim = kKvHeads * kHeadDim;
    constexpr int kGroup = kHeads / kKvHeads;  // 8 q heads per kv head
    const int iters = iters_for_seq(seq);
    const int qk_n = align_up(seq, 16);
    const int pv_k = align_up(seq, 32);

    std::printf("\n[seq=%d] decode, total_len=%d, qk_N=%d, pv_K=%d\n",
                seq, seq, qk_n, pv_k);

    // ---------- CPU 基线：完整一层 attention ----------
    std::vector<float>    q((size_t)kHidden, 0.01f);
    std::vector<float>    out((size_t)kHidden, 0.0f);
    std::vector<uint16_t> k_cache((size_t)seq * kKvDim, 0);
    std::vector<uint16_t> v_cache((size_t)seq * kKvDim, 0);
    fill_f16(k_cache, 11);
    fill_f16(v_cache, 17);

    const double cpu_layer_us = bench_us([&] {
        op_attention_decode(q.data(), k_cache.data(), v_cache.data(),
                            out.data(), seq, kHeads, kKvHeads, kHeadDim);
    }, iters);
    std::printf("    cpu_layer=%.1fus  cpu_36layers=%.1fms\n",
                cpu_layer_us, cpu_layer_us * 36.0 / 1000.0);

    // ---------- QK^T: [8,128] x [128,seq] ----------
    CaseResult qk_native = run_case("QK^T native", kGroup, kHeadDim, qk_n, 1, iters);
    CaseResult qk_normal = run_case("QK^T normal", kGroup, kHeadDim, qk_n, 0, iters);

    // ---------- PV: [8,seq] x [seq,128] ----------
    CaseResult pv_native = run_case("score@V native", kGroup, pv_k, kHeadDim, 1, iters);
    CaseResult pv_normal = run_case("score@V normal", kGroup, pv_k, kHeadDim, 0, iters);

    // ---------- QK^T 备选：K_g 当 A，Q^T 当 B ----------
    // A=[bucket,128]（就是 K cache，只做一次 strided 拷贝），B=[128,16]（4KB），
    // C=[bucket,16]。不需要转置整个 K cache，N=16 天然对齐。
    int bucket = 64;
    while (bucket < seq) bucket <<= 1;
    CaseResult qk_alt = run_case("QK^T alt normal", bucket, kHeadDim, 16, 0, iters);

    // ---------- PV 也走 A 侧：V^T[128,bucket] x scores^T[bucket,16] ----------
    CaseResult pv_alt = run_case("PV alt normal", kHeadDim, pv_k, 16, 0, iters);
    std::vector<uint16_t> vt((size_t)kHeadDim * pv_k, 0);
    const double vt_us = bench_us([&] {
        for (int s = 0; s < seq; ++s) {
            const uint16_t* src = v_cache.data() + (size_t)s * kKvDim;
            for (int d = 0; d < kHeadDim; ++d) {
                vt[(size_t)d * pv_k + s] = src[d];
            }
        }
    }, iters);

    // K_g 从 [seq,256] 拷成连续 [bucket,128]（strided copy）
    std::vector<uint16_t> k_group((size_t)bucket * kHeadDim, 0);
    const double repack_us = bench_us([&] {
        for (int s = 0; s < seq; ++s) {
            std::memcpy(k_group.data() + (size_t)s * kHeadDim,
                        k_cache.data() + (size_t)s * kKvDim,
                        (size_t)kHeadDim * sizeof(uint16_t));
        }
    }, iters);

    // C=[bucket,16] -> scores[16,seq] f32（转置 + 缩放）
    std::vector<uint16_t> c_alt((size_t)bucket * kHeads, 0);
    std::vector<float>    scores_alt((size_t)kHeads * seq, 0.0f);
    const float scale = 1.0f / std::sqrt((float)kHeadDim);
    const double pack_us = bench_us([&] {
        for (int s = 0; s < seq; ++s) {
            const uint16_t* row = c_alt.data() + (size_t)s * kHeads;
            for (int h = 0; h < kHeads; ++h) {
                scores_alt[(size_t)h * seq + s] = f16_to_f32(row[h]) * scale;
            }
        }
    }, iters);

    // scores[8,seq] -> f16 A[8,pv_k]，给 PV 用
    std::vector<uint16_t> a_pv((size_t)kGroup * pv_k, 0);
    const double spack_us = bench_us([&] {
        for (int h = 0; h < kGroup; ++h) {
            const float* src = scores_alt.data() + (size_t)h * seq;
            uint16_t* dst = a_pv.data() + (size_t)h * pv_k;
            for (int s = 0; s < seq; ++s) dst[s] = f32_to_f16(src[s]);
        }
    }, iters);

    // ---------- 若 K cache 未转置，每 token 还要一次 transpose ----------
    std::vector<uint16_t> k_transposed((size_t)kHeadDim * qk_n, 0);
    auto transpose_k = [&](int block) {
        for (int s0 = 0; s0 < seq; s0 += block) {
            const int s1 = std::min(s0 + block, seq);
            for (int d0 = 0; d0 < kHeadDim; d0 += block) {
                const int d1 = std::min(d0 + block, kHeadDim);
                for (int s = s0; s < s1; ++s) {
                    const uint16_t* src = k_cache.data() + (size_t)s * kKvDim;
                    for (int d = d0; d < d1; ++d) {
                        k_transposed[(size_t)d * qk_n + s] = src[d];
                    }
                }
            }
        }
    };
    const double transpose_us = bench_us([&] {
        for (int s = 0; s < seq; ++s) {
            const uint16_t* src = k_cache.data() + (size_t)s * kKvDim;
            for (int d = 0; d < kHeadDim; ++d) {
                k_transposed[(size_t)d * qk_n + s] = src[d];
            }
        }
    }, iters);
    const double transpose32_us = bench_us([&] { transpose_k(32); }, iters);
    const double transpose64_us = bench_us([&] { transpose_k(64); }, iters);
    std::printf("    K transpose naive=%.1fus block32=%.1fus block64=%.1fus\n",
                transpose_us, transpose32_us, transpose64_us);

    // ---------- CPU 侧 softmax（NPU 做不到）----------
    std::vector<float> scores((size_t)kHeads * seq, 0.0f);
    std::vector<uint16_t> c_f16((size_t)kGroup * qk_n, 0);
    const double cvt_us = bench_us([&] {
        for (int h = 0; h < kHeads; ++h) {
            const uint16_t* src = c_f16.data() + (size_t)(h % kGroup) * qk_n;
            float* dst = scores.data() + (size_t)h * seq;
            for (int i = 0; i < seq; ++i) dst[i] = f16_to_f32(src[i]);
        }
    }, iters);
    const double softmax_us = bench_us([&] {
        op_softmax(scores.data(), kHeads, seq);
    }, iters);
    std::printf("    softmax: cvt=%.1fus softmax=%.1fus\n", cvt_us, softmax_us);
    std::printf("    alt path: repack K_g=%.1fus  C transpose+scale=%.1fus  "
                "scores->f16=%.1fus\n", repack_us, pack_us, spack_us);

    // ---------- 每层估算：2 kv head x (QK + PV) + softmax ----------
    const double tail = cvt_us + softmax_us;
    if (qk_native.ok && pv_native.ok) {
        const double npu_layer_us =
            2.0 * qk_native.total_us + 2.0 * pv_native.total_us + tail;
        std::printf("    >>> native: npu_layer=%.1fus  36layers=%.1fms  "
                    "cpu=%.1fms  speedup=%.2fx\n",
                    npu_layer_us, npu_layer_us * 36.0 / 1000.0,
                    cpu_layer_us * 36.0 / 1000.0, cpu_layer_us / npu_layer_us);
    }
    if (qk_normal.ok && pv_normal.ok) {
        // 乐观：K cache 已转置，B 只需 memcpy
        const double optimistic_us =
            2.0 * qk_normal.total_us + 2.0 * pv_normal.total_us + tail;
        // 现实：每 token 额外做一次 K transpose
        const double realistic_us = optimistic_us +
            2.0 * std::min(transpose32_us, transpose64_us);
        std::printf("    >>> normal(乐观): npu_layer=%.1fus 36layers=%.1fms "
                    "speedup=%.2fx\n",
                    optimistic_us, optimistic_us * 36.0 / 1000.0,
                    cpu_layer_us / optimistic_us);
        std::printf("    >>> normal(现实): npu_layer=%.1fus 36layers=%.1fms "
                    "speedup=%.2fx\n",
                    realistic_us, realistic_us * 36.0 / 1000.0,
                    cpu_layer_us / realistic_us);
    }
    if (qk_alt.ok && pv_normal.ok) {
        const double alt_us =
            2.0 * qk_alt.total_us + 2.0 * pv_normal.total_us +
            2.0 * repack_us + pack_us + softmax_us + 2.0 * spack_us;
        std::printf("    >>> alt(K as A): npu_layer=%.1fus 36layers=%.1fms "
                    "speedup=%.2fx\n",
                    alt_us, alt_us * 36.0 / 1000.0, cpu_layer_us / alt_us);
    }
    if (qk_alt.ok && pv_alt.ok) {
        // 全部变化量走 A：QK 的 K^T 与 PV 的 V^T 都是 repack/transpose
        const double alt2_us =
            2.0 * qk_alt.total_us + 2.0 * pv_alt.total_us +
            2.0 * repack_us + 2.0 * vt_us +
            pack_us + softmax_us + 2.0 * spack_us;
        std::printf("    >>> alt2(full A-side): npu_layer=%.1fus "
                    "36layers=%.1fms speedup=%.2fx (Vt=%.1fus)\n",
                    alt2_us, alt2_us * 36.0 / 1000.0,
                    cpu_layer_us / alt2_us, vt_us);
    }
}

// 最小 GEMM 正确性：A/B 全 1，期望 C = K
int verify_case(bool dynamic, int M, int layout) {
    constexpr int K = 128;
    constexpr int N = 256;
    std::vector<uint16_t> a((size_t)M * K);
    std::vector<uint16_t> b((size_t)K * N);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            a[(size_t)m * K + k] =
                f32_to_f16(std::sin((float)(m * 17 + k * 3) * 0.031f) * 0.5f);
        }
    }
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            b[(size_t)k * N + n] =
                f32_to_f16(std::cos((float)(k * 11 + n * 5) * 0.027f) * 0.5f);
        }
    }
    auto ref_dot = [&](int m, int n) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += f16_to_f32(a[(size_t)m * K + k]) *
                   f16_to_f32(b[(size_t)k * N + n]);
        }
        return sum;
    };
    const float ref_first = ref_dot(0, 0);
    const float ref_last = ref_dot(M - 1, N - 1);

    rknn_matmul_info info{};
    info.M = dynamic ? 1 : M;
    info.K = K;
    info.N = N;
    info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT16;
    info.B_layout = layout;
    info.AC_layout = 0;
    info.B_quant_type = 0;
    info.AC_quant_type = 0;

    rknn_matmul_ctx ctx = 0;
    rknn_matmul_io_attr attr{};
    rknn_matmul_shape dyn_shapes[2] = {{1, K, N}, {M, K, N}};
    rknn_matmul_io_attr dyn_io[2]{};
    int rc = 0, rs = 0, ra = 0, rb = 0, rcc = 0, rr = 0;
    if (dynamic) {
        rc = rknn_matmul_create_dynamic_shape(&ctx, &info, 2, dyn_shapes, dyn_io);
        attr = dyn_io[1];
    } else {
        rc = rknn_matmul_create(&ctx, &info, &attr);
    }
    if (rc < 0) {
        std::printf("[verify dyn=%d M=%d layout=%d] create=%d\n",
                    (int)dynamic, M, layout, rc);
        return -1;
    }

    // 严格按 NpuLinear 的顺序：先 B，再 A/C
    auto* B = rknn_create_mem(ctx, attr.B.size);
    int rconv = 0;
    if (layout == 1) {
        rconv = rknn_B_normal_layout_to_native_layout(
            b.data(), B->virt_addr, K, N, &info);
    } else {
        std::memcpy(B->virt_addr, b.data(), (size_t)K * N * 2);
    }
    rb = rknn_matmul_set_io_mem(ctx, B, dynamic ? &dyn_io[0].B : &attr.B);

    auto* A = rknn_create_mem(ctx, attr.A.size);
    auto* C = rknn_create_mem(ctx, attr.C.size);
    std::memcpy(A->virt_addr, a.data(), (size_t)M * K * 2);
    if (dynamic) {
        rs = rknn_matmul_set_dynamic_shape(ctx, &dyn_shapes[1]);
    }
    ra = rknn_matmul_set_io_mem(ctx, A, &attr.A);
    rcc = rknn_matmul_set_io_mem(ctx, C, &attr.C);
    rr = rknn_matmul_run(ctx);

    const uint16_t* c = reinterpret_cast<const uint16_t*>(C->virt_addr);
    std::printf("[verify dyn=%d M=%d layout=%d] create=%d conv=%d setB=%d "
                "setshape=%d setA=%d setC=%d run=%d | "
                "C[0]=%.4f ref=%.4f  C[last]=%.4f ref=%.4f\n",
                (int)dynamic, M, layout, rc, rconv, rb, rs, ra, rcc, rr,
                (double)f16_to_f32(c[0]), (double)ref_first,
                (double)f16_to_f32(c[(size_t)M * N - 1]), (double)ref_last);

    rknn_destroy_mem(ctx, A);
    rknn_destroy_mem(ctx, B);
    rknn_destroy_mem(ctx, C);
    rknn_matmul_destroy(ctx);
    return 0;
}

int run_verify_matmul() {
    verify_case(false, 1, 0);
    verify_case(false, 1, 1);
    verify_case(false, 8, 0);
    verify_case(false, 8, 1);
    verify_case(true, 8, 0);
    verify_case(true, 8, 1);
    return 0;
}

// ============================================================
// 方案 A 验证：RK3588 f16 B 的 native layout
//   (N/16, K/32, 16, 32)：
//   index(k,n) = ((n/16)*(K/32) + (k/32))*16*32 + (n%16)*32 + (k%32)
// 1) 与 rknn_B_normal_layout_to_native_layout 的输出逐元素比对；
// 2) 测「预 native 缓存 -> memcpy + set_io_mem(native)」的耗时；
// 3) 测单 token 增量写入 dma B 的耗时（QK 追加一列 / PV 追加一行）。
// ============================================================
int run_verify_native() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // 崩溃时保留现场
    struct Case { int M, K, N; const char* tag; };
    const Case cases[] = {
        {8, 128, 256, "QK K=128 N=256"},
        {8, 256, 128, "PV K=256 N=128"},
        {8, 128, 1024, "QK K=128 N=1024"},
        {8, 1024, 128, "PV K=1024 N=128"},
    };

    for (const Case& c : cases) {
        const int M = c.M, K = c.K, N = c.N;
        std::printf("\n[native] %s M=%d K=%d N=%d\n", c.tag, M, K, N);

        std::vector<uint16_t> normal((size_t)K * N);
        for (int k = 0; k < K; ++k) {
            for (int n = 0; n < N; ++n) {
                normal[(size_t)k * N + n] =
                    f32_to_f16((float)(((size_t)k * N + n) % 2000));
            }
        }

        rknn_matmul_info info{};
        info.M = M; info.K = K; info.N = N;
        info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT16;
        info.B_layout = 1;  // native
        info.AC_layout = 0;
        info.B_quant_type = 0;
        info.AC_quant_type = 0;

        rknn_matmul_ctx ctx = 0;
        rknn_matmul_io_attr attr{};
        int ret = rknn_matmul_create(&ctx, &info, &attr);
        if (ret < 0) {
            std::printf("  create failed %d\n", ret);
            continue;
        }
        std::printf("  ctx=%p attr A=%u B=%u C=%u\n", (void*)ctx,
                    attr.A.size, attr.B.size, attr.C.size);
        auto* A = rknn_create_mem(ctx, attr.A.size);
        auto* B = rknn_create_mem(ctx, attr.B.size);
        auto* C = rknn_create_mem(ctx, attr.C.size);
        if (!A || !B || !C) {
            std::printf("  create_mem failed A=%p B=%p C=%p\n",
                        (void*)A, (void*)B, (void*)C);
            rknn_matmul_destroy(ctx);
            continue;
        }
        std::printf("  mem ok, calling B layout conversion...\n");
        ret = rknn_B_normal_layout_to_native_layout(
            normal.data(), B->virt_addr, K, N, &info);
        if (ret < 0) {
            std::printf("  B layout failed %d\n", ret);
        }
        std::printf("  attr.B.size=%u, K*N*2=%zu\n",
                    attr.B.size, (size_t)K * N * 2);

        // 校验公式
        const uint16_t* ref = reinterpret_cast<const uint16_t*>(B->virt_addr);
        auto idx_of = [&](int k, int n) -> size_t {
            return (((size_t)(n / 16) * (K / 32) + (k / 32)) * 16 +
                    (n % 16)) * 32 + (k % 32);
        };
        int mismatch = 0;
        int shown = 0;
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                const uint16_t want = normal[(size_t)k * N + n];
                const uint16_t got = ref[idx_of(k, n)];
                if (want != got) {
                    if (shown < 5) {
                        std::printf("  MISMATCH k=%d n=%d want=%u got=%u\n",
                                    k, n, (unsigned)want, (unsigned)got);
                        ++shown;
                    }
                    ++mismatch;
                }
            }
        }
        std::printf("  formula mismatches=%d / %d\n", mismatch, K * N);

        // 预 native 缓存 -> dma B + set_io_mem(native)
        std::vector<uint16_t> pre_native(attr.B.size / 2);
        std::memcpy(pre_native.data(), B->virt_addr, attr.B.size);
        std::vector<uint16_t> a_host((size_t)M * K, f32_to_f16(1.0f));
        std::vector<uint16_t> c_host((size_t)M * N, 0);
        std::memcpy(A->virt_addr, a_host.data(), (size_t)M * K * 2);
        // 顺序：先 B，再 A/C
        rknn_matmul_set_io_mem(ctx, B, &attr.B);
        rknn_matmul_set_io_mem(ctx, A, &attr.A);
        rknn_matmul_set_io_mem(ctx, C, &attr.C);

        const double bound_us = bench_us([&] {
            std::memcpy(B->virt_addr, pre_native.data(), attr.B.size);
            rknn_matmul_set_io_mem(ctx, B, &attr.B);
            rknn_matmul_run(ctx);
            std::memcpy(c_host.data(), C->virt_addr, (size_t)M * N * 2);
        }, 50);
        const double bcopy_us = bench_us([&] {
            std::memcpy(B->virt_addr, pre_native.data(), attr.B.size);
        }, 50);
        const double setio_us = bench_us([&] {
            rknn_matmul_set_io_mem(ctx, B, &attr.B);
        }, 50);
        std::printf("  pre-native: memcpy=%.1fus setio=%.1fus "
                    "memcpy+setio+run+C=%.1fus\n",
                    bcopy_us, setio_us, bound_us);

        // 增量写入 dma B
        uint16_t* bm = reinterpret_cast<uint16_t*>(B->virt_addr);
        const double append_k_us = bench_us([&] {  // QK: 追加一列 n=N-1
            for (int k = 0; k < K; ++k) bm[idx_of(k, N - 1)] = normal[(size_t)k * N + N - 1];
        }, 200);
        const double append_row_us = bench_us([&] {  // PV: 追加一行 k=K-1
            for (int n = 0; n < N; ++n) bm[idx_of(K - 1, n)] = normal[(size_t)(K - 1) * N + n];
        }, 200);
        std::printf("  append column(N)=%.2fus  append row(K)=%.2fus\n",
                    append_k_us, append_row_us);

        rknn_destroy_mem(ctx, A);
        rknn_destroy_mem(ctx, B);
        rknn_destroy_mem(ctx, C);
        rknn_matmul_destroy(ctx);
    }
    return 0;
}

// RoPE：NPU（q·R_m）vs CPU 参考
int run_check_rope() {
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 2;
    constexpr int kHeadDim = 128;
    constexpr int kHalf = kHeadDim / 2;

    setenv("RKLLM_ROPE_NPU", "1", 1);
    auto op = make_rope_decode_npu();
    if (!op) {
        std::printf("[rope-check] make_rope_decode_npu() returned nullptr\n");
        return 1;
    }

    std::vector<float> q((size_t)kHeads * kHeadDim);
    std::vector<float> k((size_t)kKvHeads * kHeadDim);
    std::vector<float> cos_row(kHalf), sin_row(kHalf);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = std::sin((float)(i * 13 % 101) * 0.07f) * 0.5f;
    }
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = std::sin((float)(i * 29 % 97) * 0.05f) * 0.5f;
    }
    for (int i = 0; i < kHalf; ++i) {
        const float angle = (float)i * 0.017f;
        cos_row[i] = std::cos(angle);
        sin_row[i] = std::sin(angle);
    }

    std::vector<float> qref = q;
    std::vector<float> kref = k;
    auto rope_one = [&](float* v) {
        for (int i = 0; i < kHalf; ++i) {
            const float v0 = v[i];
            const float v1 = v[i + kHalf];
            v[i] = v0 * cos_row[i] - v1 * sin_row[i];
            v[i + kHalf] = v0 * sin_row[i] + v1 * cos_row[i];
        }
    };
    for (int h = 0; h < kHeads; ++h) rope_one(qref.data() + h * kHeadDim);
    for (int h = 0; h < kKvHeads; ++h) rope_one(kref.data() + h * kHeadDim);

    const bool ok = op->forward(q.data(), k.data(), cos_row.data(), sin_row.data(),
                                123, kHeads, kKvHeads, kHeadDim);
    auto compare = [&](const char* tag, const std::vector<float>& got,
                       const std::vector<float>& ref) {
        double max_abs = 0.0, sum_abs = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs((double)got[i] - (double)ref[i]);
            max_abs = std::max(max_abs, d);
            sum_abs += d;
        }
        std::printf("[rope-check] %s ok=%d max_abs=%.6f mean_abs=%.6f\n",
                    tag, (int)ok, max_abs, sum_abs / (double)ref.size());
    };
    compare("q", q, qref);
    compare("k", k, kref);

    const double fwd_us = bench_us([&] {
        op->forward(q.data(), k.data(), cos_row.data(), sin_row.data(),
                    123, kHeads, kKvHeads, kHeadDim);
    }, 100);
    std::printf("[rope-check] forward avg = %.1f us (2 matmul + conversion, "
                "R cached)\n", fwd_us);

    // 每次位置变化都重建 R_m：量化“预处理旋转矩阵”最多能省多少
    int pos_vary = 200;
    const double fwd_rebuild_us = bench_us([&] {
        op->forward(q.data(), k.data(), cos_row.data(), sin_row.data(),
                    pos_vary++, kHeads, kKvHeads, kHeadDim);
    }, 100);
    std::printf("[rope-check] forward with R rebuild avg = %.1f us "
                "(rebuild costs %.1f us)\n",
                fwd_rebuild_us, fwd_rebuild_us - fwd_us);
    op->destroy();
    return 0;
}

// NPU 实现 vs CPU 参考的数值对齐检查
int run_check() {
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 2;
    constexpr int kHeadDim = 128;
    constexpr int kKvDim = kKvHeads * kHeadDim;
    constexpr int kCap = 4096;

    setenv("RKLLM_ATTN_NPU", "1", 1);  // 默认关闭，probe 显式开启
    auto op = make_attention_decode_npu();
    if (!op) {
        std::printf("[check] make_attention_decode_npu() returned nullptr\n");
        return 1;
    }

    for (int total_len : {256, 1000, 1024, 2048}) {
        std::vector<float> q((size_t)kHeads * kHeadDim);
        std::vector<uint16_t> k((size_t)total_len * kKvDim);
        std::vector<uint16_t> v((size_t)total_len * kKvDim);

        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = std::sin((float)(i * 17 % 101) * 0.1f) * 0.5f;
        }
        for (size_t i = 0; i < k.size(); ++i) {
            k[i] = f32_to_f16(std::sin((float)(i * 13 % 97) * 0.07f) * 0.5f);
            v[i] = f32_to_f16(std::sin((float)(i * 29 % 89) * 0.05f) * 0.5f);
        }

        std::vector<float> ref((size_t)kHeads * kHeadDim, 0.0f);
        std::vector<float> got((size_t)kHeads * kHeadDim, 0.0f);
        op_attention_decode(q.data(), k.data(), v.data(), ref.data(),
                            total_len, kHeads, kKvHeads, kHeadDim);

        const bool ok = op->forward(q.data(), k.data(), v.data(), 0, kCap,
                                    got.data(), total_len,
                                    kHeads, kKvHeads, kHeadDim);
        double max_abs = 0.0, sum_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        size_t worst_i = 0;
        int bad_by_head[kHeads] = {0};
        double max_by_head[kHeads] = {0.0};
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs((double)got[i] - (double)ref[i]);
            if (d > max_abs) { max_abs = d; worst_i = i; }
            sum_abs += d;
            dot += (double)got[i] * (double)ref[i];
            na += (double)got[i] * (double)got[i];
            nb += (double)ref[i] * (double)ref[i];
            const int h = (int)(i / kHeadDim);
            if (d > 1e-3) bad_by_head[h]++;
            max_by_head[h] = std::max(max_by_head[h], d);
        }
        const double mean_abs = sum_abs / (double)ref.size();
        const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
        std::printf("[check] total_len=%d ok=%d max_abs=%.6f mean_abs=%.6f "
                    "cos=%.8f  got[0..3]=%.4f %.4f %.4f %.4f  "
                    "ref[0..3]=%.4f %.4f %.4f %.4f\n",
                    total_len, (int)ok, max_abs, mean_abs, cos,
                    got[0], got[1], got[2], got[3],
                    ref[0], ref[1], ref[2], ref[3]);
        std::printf("         worst idx=%zu head=%zu dim=%zu | per-head bad/max:",
                    worst_i, worst_i / kHeadDim, worst_i % kHeadDim);
        for (int h = 0; h < kHeads; ++h) {
            std::printf(" %d:%d/%.3f", h, bad_by_head[h], max_by_head[h]);
        }
        std::printf("\n");

        const double fwd_us = bench_us([&] {
            op->forward(q.data(), k.data(), v.data(), 0, kCap, got.data(),
                        total_len, kHeads, kKvHeads, kHeadDim);
        }, 10);
        std::printf("         op->forward avg = %.1f us\n", fwd_us);
    }
    op->destroy();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--check") == 0) {
        return run_check();
    }
    if (argc > 1 && std::strcmp(argv[1], "--verify-matmul") == 0) {
        return run_verify_matmul();
    }
    if (argc > 1 && std::strcmp(argv[1], "--verify-native") == 0) {
        return run_verify_native();
    }
    if (argc > 1 && std::strcmp(argv[1], "--check-rope") == 0) {
        return run_check_rope();
    }
    std::printf("probe_attention_npu: decode attention, 3B shapes "
                "(16 heads / 2 kv heads / head_dim 128, GQA group=8)\n");
    std::printf("baseline: CPU op_attention_decode; NPU: rknn_matmul f16\n");
    std::printf("native = B 转 native layout，normal = B 直接 memcpy\n");

    const int seqs[] = {64, 256, 1000, 1024, 4096};
    for (int seq : seqs) run_one_seq(seq);
    return 0;
}
