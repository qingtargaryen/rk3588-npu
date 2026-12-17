# 08 · Attention 上 NPU 的实验记录

本文记录把 decode attention 从 CPU 搬到 RK3588 NPU 的完整实验、实测数据和结论。
**结论：第一版 normal layout 不划算；最终方案（native-layout K/V 缓存）在 1K 以上有效，
代码保留但默认关闭。** 实现细节见 [09-attention-npu-implementation.md](09-attention-npu-implementation.md)。

## 1. 结论先行

最终方案（A：native-layout K/V 缓存）在多板 978 token 端到端上：

| 方案 | decode | stage attention | 相对 CPU |
|---|---:|---:|---:|
| CPU | 513.4 ms/token | 4.44 ms/层 | 1.00× |
| NPU，normal layout（第一版） | 649.7 ms/token | 6.9 ms/层 | 0.79× |
| **NPU，native layout（方案 A）** | **465.3 ms/token** | **1.59 ms/层** | **1.10× / 2.79×** |

隔离探针里（1024 token）`forward` 从 3.02 ms 降到 **0.94 ms**。

根因不是算力，而是接口：`rknn_matmul_set_io_mem(B)` 的成本与 B 大小成正比，
而 attention 的 K/V 每个 token 都在变、且天然落在 B 侧。解法是不要让 B 变化：
**把 K/V 直接维护成 B 的 native layout，每 token 只做增量写入**。

## 2. 目标与两版设计

现有分工是「NPU 只做线性层，attention 在 CPU」。decode 时 CPU attention 随上下文
线性增长（隔离环境 1000 token 约 1.5 ms/层；actor 内更高），于是假设：
把 `QKᵀ` 和 `score@V` 两个 GEMM 放到 NPU，可以利用 NPU 吞吐抵消 CPU 开销。

公共形状（[op_attention_npu.h](../core/include/ops/op_attention_npu.h)）：

- 只处理 decode（`seq == 1`）；prefill 仍走 CPU `op_attention`。
- GQA，`group = n_heads / n_kv_heads`：
  - `QKᵀ`：A=`[group, head_dim]` × B=`Kᵀ[head_dim, N]` → C=`[group, N]`
  - `PV`：A=`[group, N]` × B=`V[N, head_dim]` → C=`[group, head_dim]`
- N/K 对齐：N 必须是 16 的倍数，K 必须是 32 的倍数；按 2 的幂分桶。
- softmax / mask 仍在 CPU。
- 失败或长度不满足时回落到 CPU `op_attention_decode`。

两版实现的区别：

| | 第一版 | 最终版（方案 A） |
|---|---|---|
| B layout | normal（`B_layout=0`） | **native（`B_layout=1`）** |
| K/V 存放 | 原 KV cache + 转置 K 副本 | op 内部按 native layout 维护 K/V |
| 每 token B 更新 | 整体 memcpy，但 `set_io_mem(B)` 是 O(K·N) | 增量写 + memcpy，`set_io_mem(native)` 很便宜 |
| 结果 | 比 CPU 慢（0.79×） | 比 CPU 快（1.10× @ 978 token） |

环境变量：

| 变量 | 默认 | 含义 |
|---|---|---|
| `RKLLM_ATTN_NPU` | off | `1/on/npu/true` 才启用 |
| `RKLLM_ATTN_NPU_MIN_LEN` | 256 | 最小上下文长度 |
| `RKLLM_ATTN_NPU_CAP` | 4096 | native K/V 缓存容量上限 |

集成点：`execute_loaded_layers`（分布式 stage 路径）和 `forward_internal`（单进程路径）
的 decode attention。模型只需要把 normal KV cache 和层号传给 op；native 缓存、
增量追加、bucket 切换的 re-tile 都在 op 内部完成。请求重置/快照恢复时调用
`IAttentionDecodeNpu::reset()` 丢弃旧缓存。

## 3. 微基准

探针：[targets/rk3588/src/tools/probe_attention_npu.cpp](../targets/rk3588/src/tools/probe_attention_npu.cpp)，
板端原生编译后运行：

```bash
./probe_attention_npu            # 各 seq 的分阶段耗时
./probe_attention_npu --check    # NPU vs CPU 数值对齐
./probe_attention_npu --verify-matmul  # 最小 GEMM 布局/形状验证
```

3B 形状（16 q heads / 2 kv heads / head_dim 128，group=8），decode：

| seq | CPU/层 | QK setio(B) | PV setio(B) | QK run | PV run |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.22 ms | 35 µs | 35 µs | 30 µs | 30 µs |
| 256 | 0.60 ms | 134 µs | 134 µs | 36 µs | 35 µs |
| 1000 | 1.45 ms | 509 µs | 531 µs | 88 µs | 67 µs |
| 1024 | 1.59 ms | 518 µs | 534 µs | 95 µs | 68 µs |
| 4096 | 6.4–7.0 ms | 2309 µs | 2498 µs | 296 µs | 285 µs |

关键观察：**GEMM 本身不慢，B 的 `set_io_mem` 才是瓶颈**，且随 B 大小（≈ `seq`）线性增长。
每层有 4 个这样的 GEMM（2×QK + 2×PV），1024 token 时仅重绑就要约 2 ms/层。

隔离环境下 `NpuAttentionDecode::forward` 的单次耗时：

| total_len | 256 | 1000 | 1024 | 2048 |
|---|---:|---:|---:|---:|
| forward | 1.52 ms | 3.07 ms | 3.02 ms | 6.64 ms |

之前按「memcpy + run」估算的“乐观 2–3×”没有包含 `set_io_mem`，因此不成立。

### 3.1 方案 A：native-layout K/V 缓存（最终实现）

RK3588 f16 B 的 native layout 是 `(N/16, K/32, 16, 32)`：

```text
index(k, n) = ((n/16) * (K/32) + (k/32)) * 16 * 32 + (n%16) * 32 + (k%32)
```

探针 `--verify-native` 用 `rknn_B_normal_layout_to_native_layout` 的输出做逐元素比对，
4 组 attention 形状（QK/PV × 256/1024）全部 **0 mismatch**。

思路是把 K/V 直接按这个 layout 维护一份缓存：

- 同一 bucket 内，每个新 token 只追加自己那部分（QK 追加一列，PV 追加一行）；
- bucket 变化或请求重置时，从 normal KV cache 整体 re-tile 一次（O(seq)，摊薄）。

1024 token 的实测：

| 项 | 值 |
|---|---:|
| 预 native 缓存 → memcpy + set_io_mem(native) + run + C（QK） | **158 µs** |
| 同上（PV） | **133 µs** |
| 原来的 normal-layout 路径（QK / PV） | ~625 / ~615 µs |
| 单 token 增量写（QK 追加一列 / PV 追加一行） | 0.36 / 0.32 µs |

`NpuAttentionDecode::forward`（隔离环境，steady state）：

| total_len | 256 | 1000 | 1024 | 2048 |
|---|---:|---:|---:|---:|
| normal layout（第一版） | 1.52 ms | 3.07 ms | 3.02 ms | 6.64 ms |
| **native layout（方案 A）** | **0.62 ms** | **0.93 ms** | **0.94 ms** | **1.80 ms** |

和 CPU（0.60 / 1.45 / 1.59 / ~3.2 ms）相比，1K 以上有 1.6–1.8×。
方案 A 的内存代价：cap=4096 时每层约 4 MB（K+V），36 层约 144 MB，
分板后 board1 约 64 MB、board2 约 80 MB；按 2 的幂 bucket 懒分配。

## 4. 多板端到端

3B，分布式切分 head `[0,4)` / stage `[4,24)` / tail `[24,36)`，prompt 978 token，
同一部署只切换 attention 后端：

| 配置 | decode | head 计算 | stage 计算 | tail 计算 | stage attention |
|---|---:|---:|---:|---:|---:|
| CPU（`RKLLM_ATTN_NPU=0`） | 513.4 ms | 40.6 | 267.9 | 186.6 | 88.70 ms（4.44 ms/层） |
| NPU normal（第一版） | 649.7 ms | 58.9 | 341.3 | 231.3 | ~139 ms（~6.9 ms/层） |
| **NPU native（方案 A）** | **465.3 ms** | **37.8** | **228.8** | **182.2** | **31.77 ms（1.59 ms/层）** |

- 方案 A 端到端比 CPU 快 **1.10×**（省 48 ms/token）；
- stage attention 快 **2.79×**（4.44 → 1.59 ms/层）；
- 第一版 normal layout 反而慢（0.79×），profile 每层 6.9 ms，和隔离探针的 3.0 ms
  差距来自 actor 内大量 RKNN context 与内存压力。

注意：隔离探针里 CPU attention 只要约 1.6 ms/层，但 actor 里 stage 的 CPU attention
是 4.44 ms/层（板2 CPU 争用），所以真实收益比微基准更大。

## 5. 第一版为什么调不动（方案 A 已解决）

### 5.1 只有 B 需要重绑，但 B 最贵

用 `RKLLM_ATTN_REBIND_MASK` 逐位测试：

| mask | 重绑内容 | 结果 |
|---|---|---|
| 7 | B+A+C | 正确 |
| 3 | B+A | 正确 |
| 1 | B | **正确** |
| 2 | A | 输出全 0 |
| 5 | B+C | 正确 |
| 6 | A+C | 输出全 0 |

A/C 的绑定是持久的，只有 B 必须每次 run 前重绑——而 B 恰好是成本最高的那个。
mask=1 与 mask=7 的 forward 延迟几乎相同（约 3.1–3.3 ms）。

### 5.2 把变化量挪到 A 侧也不行

- `QKᵀ` 改写成 `K_g × Qᵀ`：B 只有 `[128,16]`（4 KB），setio 约 10 µs；
  但 `M=seq, N=16` 的形状在 NPU 上很低效（run 350 µs@1024、508 µs@4096），
  还要额外转置/缩放 C。
- `PV` 改成 `Vᵀ × scoreᵀ`：K=seq 且 N=16，run 约 318 µs@1024、450 µs@4096；
  还要把 V 转置进 A，朴素标量转置在 4096 时约 2.3 ms。
- 完整 A 侧方案（alt2）相对 CPU：0.89×（64）、0.84×（256）、0.51×（1000）、
  0.61×（1024）、0.78×（4096），仍然全面落后。

### 5.3 接口层面的硬约束

- `rknn_matmul` 的 context 在创建时固定 K/N，只有 M 可动态；
  attention 的自由维度是 seq，必须按 2 的幂分桶或补齐。
- `set_io_mem(B)` 是一次隐式的、与 B 大小相关的重绑定/转换，无法零拷贝更新。
- 没有融合 attention kernel、softmax 或 causal mask 的算子。

## 6. 结论与建议

1. **方案 A 有效**：把 K/V 维护成 B 的 native layout，避免每 token 的 O(K·N)
   `set_io_mem`；978 token 端到端 1.10×，actor 内 stage attention 2.79×。
2. 当前代码默认关闭（`RKLLM_ATTN_NPU` 不设置时不创建），避免在不支持的形状/硬件上
   静默退化；压测/部署时显式设 `1`。建议把默认门槛定在 512–1024 token，
   并在 4K 上下文上补测后再决定是否默认开启。
3. 开启前确认内存：native 缓存约 4 MB/层（cap=4096），36 层约 144 MB；
   当前双板切分下 board1 约 64 MB、board2 约 80 MB。board1 内存本来就紧。
4. 4K 预期收益更大（CPU actor 侧 attention 约 17 ms/层，native 预计 3–6 ms/层），
   但 4K prefill 太慢，本轮未做端到端实测。
5. 保留探针作为回归工具：`--check` 数值对齐、`--verify-native` 布局校验、
   `--verify-matmul` 最小 GEMM 形状验证。

## 7. 复现

```bash
# 1) 板上编译探针（不需要完整模型）
scp targets/rk3588/src/tools/probe_attention_npu.cpp \
    targets/rk3588/src/ops/op_attention_npu.cpp \
    core/src/ops/op_attention.cpp core/src/ops/op_softmax.cpp board:/tmp/
g++ -O3 -ffast-math -std=c++14 -march=armv8.2-a+fp16 \
    -I core/include -I <rknn>/include \
    probe_attention_npu.cpp op_attention_npu.cpp \
    op_attention.cpp op_softmax.cpp \
    -L <rknn>/aarch64 -lrknnrt -lpthread -lm -o probe_attention_npu
./probe_attention_npu --check          # NPU（native 缓存）vs CPU 数值对齐
./probe_attention_npu --verify-native  # native layout 公式/成本验证

# 2) 多板：按 docs/04-deploy.md 构建 rk3588_engine.so 并部署到两块板，
#    重启 board1 的 serve_worker.py，然后发长 prompt。
#    A/B 对比只需切换 RKLLM_ATTN_NPU=0/1，并重启 serve_worker：
RKLLM_ATTN_NPU=1 RKLLM_PROFILE=1 ./start_ray.sh Qwen2.5-3B
# 在 chroot 内：
cd /opt/rk3588-ray/ray_runtime
/opt/ray-venv/bin/python bench_pipeline.py "..." --system "<>256 token 的 system>" \
    --max-new-tokens 16
# 观察 serve_worker.log 里的 [profile-stages] attention= 字段
```
