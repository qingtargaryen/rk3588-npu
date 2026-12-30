// ============================================================
// op_attention_npu (RK3588): decode attention 的 NPU 实现
//
// 方案 A：K/V 直接用 rknn_matmul 的 B native layout 维护，避免每 token
// 做一次 O(K*N) 的 normal -> native 转换。
//
// RK3588 f16 B native layout: (N/16, K/32, 16, 32)
//   index(k,n) = ((n/16)*(K/32) + (k/32))*16*32 + (n%16)*32 + (k%32)
//
// 形状（GQA，group = n_heads / n_kv_heads）：
//   QK^T : A=[group,head_dim] x B=K_g^T[head_dim,N] -> C=[group,N]
//   PV   : A=[group,N]        x B=V_g[N,head_dim]   -> C=[group,head_dim]
//
// 每层维护一份 native K/V 缓存：
//   - 同一 bucket 内，每个新 token 只做增量写入（几十个元素）；
//   - bucket 变化或请求重置时，从 normal cache 整体 re-tile（O(seq)，摊薄）。
// ============================================================

#include "ops/op_attention_npu.h"
#include "ops/op_softmax.h"
#include "rknn_matmul_api.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

// 默认关闭。实测 normal layout 的 set_io_mem(B) 成本随 B 大小线性增长
// （1024 token 约 520us，4096 token 约 2.3ms），必须用 native 缓存；
// 需要时 RKLLM_ATTN_NPU=1 显式开启。
bool npu_attention_enabled_by_env() {
    const char* v = std::getenv("RKLLM_ATTN_NPU");
    if (!v || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "npu") == 0 || std::strcmp(v, "true") == 0;
}

int env_int(const char* name, int fallback, int min_v, int max_v) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return fallback;
    char* end = nullptr;
    long parsed = std::strtol(v, &end, 10);
    if (end == v) return fallback;
    return (int)std::max<long>(min_v, std::min<long>(max_v, parsed));
}

// RKLLM_ATTN_NPU_CORE_MASK: 选择 attention NPU matmul 使用的核。
// 支持名字：auto/0（默认 AUTO）、core0/core1/core2、0_1、0_1_2/all，
// 以及 SDK 数字掩码 1/2/4/3/7。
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
    std::fprintf(stderr, "[attn-npu] unknown RKLLM_ATTN_NPU_CORE_MASK=%s, use AUTO\n", v);
    return false;
}

// RKLLM_ATTN_NPU_MULTICORE:
//   unset/0/off        -> 单核（原路径）
//   1/on/true/2        -> 2 核：按 KV head 拆给 core0/core1
//   3/all              -> 3 核：每个 KV head 的 8 个 Q head 再拆成 3/3/2，
//                         三个 worker 各处理所有 KV head 的一个 head 分片，绑 core0/1/2
int attn_multicore_mode() {
    const char* v = std::getenv("RKLLM_ATTN_NPU_MULTICORE");
    if (!v || v[0] == '\0') return 0;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 ||
        std::strcmp(v, "false") == 0) {
        return 0;
    }
    if (std::strcmp(v, "3") == 0 || std::strcmp(v, "all") == 0 ||
        std::strcmp(v, "ALL") == 0) {
        return 3;
    }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "2") == 0 ||
        std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0) {
        return 2;
    }
    std::fprintf(stderr, "[attn-npu] unknown RKLLM_ATTN_NPU_MULTICORE=%s, use single\n", v);
    return 0;
}

// native B 的线性下标（元素，不是字节）
inline size_t native_index(int k, int n, int K, int N) {
    (void)N;
    return (((size_t)(n / 16) * (K / 32) + (k / 32)) * 16 +
            (n % 16)) * 32 + (k % 32);
}

// 一个 f16 matmul context（B 固定为 native layout）
struct MatmulIO {
    rknn_matmul_ctx    ctx = 0;
    rknn_matmul_info   info{};
    rknn_matmul_io_attr attr{};
    rknn_tensor_mem*   A = nullptr;
    rknn_tensor_mem*   B = nullptr;
    rknn_tensor_mem*   C = nullptr;

    bool init(int M, int K, int N, int forced_core = -1) {
        info = rknn_matmul_info{};
        info.M             = M;
        info.K             = K;
        info.N             = N;
        info.type          = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT16;
        info.B_layout      = 1;  // native：B 直接 memcpy，set_io_mem 便宜
        info.AC_layout     = 0;
        info.B_quant_type  = 0;
        info.AC_quant_type = 0;

        if (rknn_matmul_create(&ctx, &info, &attr) < 0) {
            ctx = 0;
            return false;
        }
        rknn_core_mask core_mask = RKNN_NPU_CORE_AUTO;
        bool apply_mask = false;
        if (forced_core >= 0) {
            core_mask = forced_core == 0 ? RKNN_NPU_CORE_0
                      : forced_core == 1 ? RKNN_NPU_CORE_1
                      : RKNN_NPU_CORE_2;
            apply_mask = true;
        } else {
            apply_mask = parse_attn_core_mask(&core_mask);
        }
        if (apply_mask) {
            if (rknn_matmul_set_core_mask(ctx, core_mask) < 0) {
                std::fprintf(stderr, "[attn-npu] set_core_mask(%d) failed\n",
                             (int)core_mask);
            }
        }
        // 顺序：先 B，再 A/C（实测反过来会静默输出 0）
        B = rknn_create_mem(ctx, attr.B.size);
        if (!B) {
            release();
            return false;
        }
        std::memset(B->virt_addr, 0, attr.B.size);
        if (rknn_matmul_set_io_mem(ctx, B, &attr.B) < 0) {
            release();
            return false;
        }

        A = rknn_create_mem(ctx, attr.A.size);
        C = rknn_create_mem(ctx, attr.C.size);
        if (!A || !C) {
            release();
            return false;
        }
        // 不要 memset C：CPU 提前写会让 cache 留下旧值。
        if (rknn_matmul_set_io_mem(ctx, A, &attr.A) < 0 ||
            rknn_matmul_set_io_mem(ctx, C, &attr.C) < 0) {
            release();
            return false;
        }
        return true;
    }

    void release() {
        if (ctx) {
            if (A) rknn_destroy_mem(ctx, A);
            if (B) rknn_destroy_mem(ctx, B);
            if (C) rknn_destroy_mem(ctx, C);
            rknn_matmul_destroy(ctx);
        }
        ctx = 0;
        A = B = C = nullptr;
    }

    uint16_t* a() const { return reinterpret_cast<uint16_t*>(A->virt_addr); }
    uint16_t* b() const { return reinterpret_cast<uint16_t*>(B->virt_addr); }
    uint16_t* c() const { return reinterpret_cast<uint16_t*>(C->virt_addr); }

    // 只有 B 需要每次 run 前重绑；A/C 持久。
    bool rebind_b() { return rknn_matmul_set_io_mem(ctx, B, &attr.B) >= 0; }
};

struct Bucket {
    static constexpr int kMaxWorkers = 3;
    int size = 0;
    int workers = 1;
    int mode = 0;
    int head_start[kMaxWorkers] = {0, 0, 0};
    int head_count[kMaxWorkers] = {0, 0, 0};
    MatmulIO qk[kMaxWorkers];
    MatmulIO pv[kMaxWorkers];

    bool init(int bucket, int group, int head_dim, int multicore_mode) {
        mode = multicore_mode;
        workers = mode == 3 ? 3 : (mode == 2 ? 2 : 1);
        if (mode == 3 && group < 3) {
            mode = 0;
            workers = 1;
        }
        if (mode == 3) {
            const int base = group / 3;
            const int rem = group % 3;
            int cursor = 0;
            for (int w = 0; w < 3; ++w) {
                head_start[w] = cursor;
                head_count[w] = base + (w < rem ? 1 : 0);
                cursor += head_count[w];
            }
        } else {
            for (int w = 0; w < workers; ++w) {
                head_start[w] = 0;
                head_count[w] = group;
            }
        }
        for (int w = 0; w < workers; ++w) {
            const int forced_core = (workers > 1) ? w : -1;
            if (!qk[w].init(head_count[w], head_dim, bucket, forced_core)) return false;
            if (!pv[w].init(head_count[w], bucket, head_dim, forced_core)) return false;
        }
        size = bucket;
        return true;
    }

    void release() {
        for (int w = 0; w < kMaxWorkers; ++w) {
            qk[w].release();
            pv[w].release();
        }
        size = 0;
        workers = 1;
        mode = 0;
    }
};

// 常驻单工作线程：主线程处理 kv_head 0，worker 线程处理 kv_head 1。
class AsyncWorker {
public:
    ~AsyncWorker() { stop(); }

    void start() {
        if (started_) return;
        started_ = true;
        thread_ = std::thread([this]() { loop(); });
    }

    void submit(std::function<void()> fn) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = std::move(fn);
            done_ = false;
            ++gen_;
        }
        cv_.notify_one();
    }

    void wait() {
        if (!started_) return;
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return done_; });
        done_ = false;
    }

    void stop() {
        if (!started_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_one();
        if (thread_.joinable()) thread_.join();
        started_ = false;
        stop_ = false;
    }

private:
    void loop() {
        uint64_t seen = 0;
        while (true) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, seen]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                fn = std::move(fn_);
            }
            if (fn) fn();
            {
                std::lock_guard<std::mutex> lk(mu_);
                done_ = true;
            }
            cv_done_.notify_all();
        }
    }

    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::function<void()> fn_;
    uint64_t gen_ = 0;
    bool started_ = false;
    bool done_ = false;
    bool stop_ = false;
};

// 每层的 native K/V 缓存
struct LayerNative {
    int bucket = 0;
    int tiled_len = 0;
    std::vector<uint16_t> k;  // [kv_head][head_dim][bucket]
    std::vector<uint16_t> v;  // [kv_head][bucket][head_dim]
};

class NpuAttentionDecode : public IAttentionDecodeNpu {
public:
    NpuAttentionDecode()
        : min_len_(env_int("RKLLM_ATTN_NPU_MIN_LEN", 256, 0, 1 << 20)),
          multicore_mode_(attn_multicore_mode()) {}

    ~NpuAttentionDecode() override { destroy(); }

    bool forward(const float* q,
                 const uint16_t* k_cache,
                 const uint16_t* v_cache,
                 int layer_key,
                 int cap_t,
                 float* out,
                 int total_len,
                 int n_heads, int n_kv_heads, int head_dim) override {
        if (disabled_) return false;
        if (!q || !k_cache || !v_cache || !out) return false;
        if (total_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) return false;
        if (n_heads % n_kv_heads != 0) return false;
        if ((head_dim & 31) != 0) return false;  // native tile 要求 K%32、N%16
        if (total_len < min_len_ || total_len > cap_t) return false;

        const int group = n_heads / n_kv_heads;
        const int kv_dim = n_kv_heads * head_dim;
        int bucket = 64;
        while (bucket < total_len) bucket <<= 1;

        Bucket* b = ensure_bucket(bucket, group, head_dim, multicore_mode_);
        if (!b) {
            disabled_ = true;
            return false;
        }

        LayerNative& lc = layers_[layer_key];
        if (!sync_layer(lc, bucket, k_cache, v_cache, total_len,
                        n_kv_heads, head_dim, kv_dim)) {
            disabled_ = true;
            return false;
        }

        const int hidden = n_heads * head_dim;
        const float scale = 1.0f / std::sqrt((float)head_dim);

        q_f16_.resize((size_t)hidden);
        for (int i = 0; i < hidden; ++i) q_f16_[i] = f32_to_f16(q[i]);
        scores_.resize((size_t)n_heads * total_len);

        // 处理某个 (kv_head, q-head 分片)：QK^T -> CPU softmax -> score@V。
        // idx 选择 MatmulIO context；多核模式下每个 context 绑定独立的 NPU 核。
        auto process_slice = [&](int idx, int g, int head_start, int head_count) -> bool {
            MatmulIO& qk = b->qk[idx];
            MatmulIO& pv = b->pv[idx];
            const int q_off = (g * group + head_start) * head_dim;
            const int score_off = (g * group + head_start) * total_len;
            const int out_off = (g * group + head_start) * head_dim;

            // ---------- QK^T ----------
            std::memcpy(qk.a(), q_f16_.data() + q_off,
                        (size_t)head_count * head_dim * sizeof(uint16_t));
            const uint16_t* kn = lc.k.data() + (size_t)g * head_dim * bucket;
            std::memcpy(qk.b(), kn, (size_t)head_dim * bucket * sizeof(uint16_t));
            if (!qk.rebind_b() || rknn_matmul_run(qk.ctx) < 0) return false;

            const uint16_t* C = qk.c();
            for (int h = 0; h < head_count; ++h) {
                const uint16_t* crow = C + (size_t)h * bucket;
                float* srow = scores_.data() + score_off + (size_t)h * total_len;
                for (int s = 0; s < total_len; ++s) {
                    srow[s] = f16_to_f32(crow[s]) * scale;
                }
            }

            // ---------- softmax（CPU）----------
            op_softmax(scores_.data() + score_off, head_count, total_len);

            // ---------- score @ V ----------
            uint16_t* A = pv.a();
            for (int h = 0; h < head_count; ++h) {
                const float* src = scores_.data() + score_off +
                                   (size_t)h * total_len;
                uint16_t* dst = A + (size_t)h * bucket;
                for (int s = 0; s < total_len; ++s) {
                    dst[s] = f32_to_f16(src[s]);
                }
                std::memset(dst + total_len, 0,
                            (size_t)(bucket - total_len) * sizeof(uint16_t));
            }
            const uint16_t* vn = lc.v.data() + (size_t)g * bucket * head_dim;
            std::memcpy(pv.b(), vn, (size_t)bucket * head_dim * sizeof(uint16_t));
            if (!pv.rebind_b() || rknn_matmul_run(pv.ctx) < 0) return false;

            const uint16_t* Cout = pv.c();
            for (int h = 0; h < head_count; ++h) {
                const uint16_t* crow = Cout + (size_t)h * head_dim;
                float* orow = out + out_off + (size_t)h * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    orow[d] = f16_to_f32(crow[d]);
                }
            }
            return true;
        };

        const bool use_multicore = multicore_mode_ >= 2 && b->workers >= 2;
        if (use_multicore && b->mode == 3) {
            // 3 核：每个 worker 负责所有 KV head 的一个 q-head 分片
            worker_.start();
            worker2_.start();
            auto run_shard = [&](int idx) -> bool {
                for (int g = 0; g < n_kv_heads; ++g) {
                    if (!process_slice(idx, g, b->head_start[idx], b->head_count[idx])) {
                        return false;
                    }
                }
                return true;
            };
            bool ok1 = false, ok2 = false;
            worker_.submit([&]() { ok1 = run_shard(1); });
            worker2_.submit([&]() { ok2 = run_shard(2); });
            const bool ok0 = run_shard(0);
            worker_.wait();
            worker2_.wait();
            if (!ok0 || !ok1 || !ok2) {
                disabled_ = true;
                return false;
            }
            return true;
        }
        if (use_multicore && b->mode == 2) {
            // 2 核：每个 worker 负责一个 KV head（要求 n_kv_heads == 2）
            worker_.start();
            bool ok1 = false;
            worker_.submit([&]() { ok1 = process_slice(1, 1, 0, group); });
            const bool ok0 = process_slice(0, 0, 0, group);
            worker_.wait();
            if (!ok0 || !ok1) {
                disabled_ = true;
                return false;
            }
            return true;
        }

        for (int g = 0; g < n_kv_heads; ++g) {
            if (!process_slice(0, g, 0, group)) {
                disabled_ = true;
                return false;
            }
        }
        return true;
    }

    void reset() override { layers_.clear(); }

    void destroy() override {
        worker_.stop();
        worker2_.stop();
        for (auto& kv : buckets_) kv.second->release();
        buckets_.clear();
        layers_.clear();
        group_ = 0;
        head_dim_ = 0;
        disabled_ = false;
    }

private:
    Bucket* ensure_bucket(int bucket, int group, int head_dim, int multicore_mode) {
        if (group != group_ || head_dim != head_dim_) {
            for (auto& kv : buckets_) kv.second->release();
            buckets_.clear();
            layers_.clear();
            group_ = group;
            head_dim_ = head_dim;
        }
        auto it = buckets_.find(bucket);
        if (it != buckets_.end()) return it->second.get();

        std::unique_ptr<Bucket> b(new Bucket());
        if (!b->init(bucket, group, head_dim, multicore_mode)) {
            std::fprintf(stderr,
                         "[attn-npu] bucket create failed M=%d K=%d N=%d\n",
                         group, head_dim, bucket);
            b->release();
            return nullptr;
        }
        Bucket* raw = b.get();
        buckets_.emplace(bucket, std::move(b));
        return raw;
    }

    // 保证 layer 的 native 缓存覆盖 [0, total_len)
    bool sync_layer(LayerNative& lc, int bucket,
                    const uint16_t* k_cache, const uint16_t* v_cache,
                    int total_len, int n_kv_heads, int head_dim, int kv_dim) {
        const size_t k_size = (size_t)n_kv_heads * head_dim * bucket;
        const size_t v_size = (size_t)n_kv_heads * bucket * head_dim;

        if (lc.bucket != bucket) {
            lc.bucket = bucket;
            lc.tiled_len = 0;
            lc.k.assign(k_size, 0);
            lc.v.assign(v_size, 0);
        }
        if (lc.k.size() != k_size) lc.k.assign(k_size, 0);
        if (lc.v.size() != v_size) lc.v.assign(v_size, 0);

        if (lc.tiled_len == total_len) {
            return true;  // 已经覆盖
        }
        if (lc.tiled_len == total_len - 1) {
            // 只追加最新一个 token
            const int s = total_len - 1;
            for (int g = 0; g < n_kv_heads; ++g) {
                uint16_t* kn = lc.k.data() + (size_t)g * head_dim * bucket;
                uint16_t* vn = lc.v.data() + (size_t)g * bucket * head_dim;
                const uint16_t* krow = k_cache + (size_t)s * kv_dim + (size_t)g * head_dim;
                const uint16_t* vrow = v_cache + (size_t)s * kv_dim + (size_t)g * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    kn[native_index(d, s, head_dim, bucket)] = krow[d];
                    vn[native_index(s, d, bucket, head_dim)] = vrow[d];
                }
            }
            lc.tiled_len = total_len;
            return true;
        }

        // 首次 / bucket 变化 / 请求重置：整体 re-tile
        for (int g = 0; g < n_kv_heads; ++g) {
            uint16_t* kn = lc.k.data() + (size_t)g * head_dim * bucket;
            uint16_t* vn = lc.v.data() + (size_t)g * bucket * head_dim;
            for (int s = 0; s < total_len; ++s) {
                const uint16_t* krow = k_cache + (size_t)s * kv_dim + (size_t)g * head_dim;
                const uint16_t* vrow = v_cache + (size_t)s * kv_dim + (size_t)g * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    kn[native_index(d, s, head_dim, bucket)] = krow[d];
                    vn[native_index(s, d, bucket, head_dim)] = vrow[d];
                }
            }
        }
        lc.tiled_len = total_len;
        return true;
    }

    std::map<int, std::unique_ptr<Bucket>> buckets_;
    std::map<int, LayerNative> layers_;
    std::vector<float>    scores_;
    std::vector<uint16_t> q_f16_;
    int group_ = 0;
    int head_dim_ = 0;
    int min_len_ = 256;
    int multicore_mode_ = 0;
    AsyncWorker worker_;
    AsyncWorker worker2_;
    bool disabled_ = false;
};

}  // namespace

std::unique_ptr<IAttentionDecodeNpu> make_attention_decode_npu() {
    if (!npu_attention_enabled_by_env()) return nullptr;
    return std::unique_ptr<IAttentionDecodeNpu>(new NpuAttentionDecode());
}
