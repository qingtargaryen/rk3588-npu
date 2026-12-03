# 编译与运行

按 `running_guide.md` 整理，只保留编译、上传和启动步骤。

## 1. 编译环境

WSL Ubuntu 22.04 安装交叉编译器：

```bash
sudo apt-get install gcc-aarch64-linux-gnu g++-aarch64-linux-gnu
```

PC 侧 Python（token 转换、调度器 tokenizer 用）：

```bash
pip install transformers
# 可选，本地对比基准用
pip install torch
```

模型目录：`models/qwen1.5b-instruct/Qwen2-1.5B-Instruct/`。

## 2. 编译 worker

```bash
cd ~/rk3588-npu/worker
export GCC_COMPILER=aarch64-linux-gnu   # 脚本报"请设置 GCC_COMPILER"时执行
./build-linux.sh
```

产物在 `worker/install/`：

- `qwen2_demo`
- `qwen2_chat`
- `worker_rpc_server`
- `librknnrt.so`

## 3. 上传到板子

板端目录是 `/root/matmul/worker_test/`。因为要跑 22.04 chroot，从板子 host 看这个目录是 `/root/22_04_rootfs/root/matmul/worker_test`：

```bash
BOARD=root@172.28.9.59
PORT=7777
DST=/root/22_04_rootfs/root/matmul/worker_test

ssh -p $PORT $BOARD "mkdir -p $DST"
scp -P $PORT worker/install/qwen2_demo \
                 worker/install/qwen2_chat \
                 worker/install/worker_rpc_server \
                 worker/install/librknnrt.so \
                 $BOARD:$DST/
```

板上已有 `librknnrt.so`（`find / -name librknnrt.so`）时可以跳过它。模型目录名必须是 `Qwen1.5B`：

```bash
scp -P $PORT -r models/qwen1.5b-instruct/Qwen2-1.5B-Instruct \
  $BOARD:$DST/Qwen1.5B
```

进板子后每次新 shell 都要执行：

```bash
chroot /root/22_04_rootfs
cd /root/matmul/worker_test
chmod +x qwen2_demo qwen2_chat worker_rpc_server
export LD_LIBRARY_PATH=/root/matmul/worker_test:$LD_LIBRARY_PATH
ulimit -n 4096
```

> 交叉编译产物需要 glibc 2.34，板子 host 是 18.04，所以必须在 chroot 里运行，否则报 `GLIBC_2.34 not found`。

## 4. 运行

### 4.1 文字转 token id（在 PC 上）

```bash
python3 -c "
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('models/qwen1.5b-instruct/Qwen2-1.5B-Instruct')
msgs = [{'role':'user','content':'你好'}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print('./qwen2_demo Qwen1.5B', ' '.join(map(str, tok.encode(text))))
"
```

### 4.2 单次推理

```bash
./qwen2_demo Qwen1.5B 151644 8948 198 2610 525 264 10950 17847 13 151645 151644 872 198 108386 101055 107748 104968 151645 151644 77091 198
```

第一个参数是模型目录，后面是 token ids；输出是生成的 token id 序列。

### 4.3 常驻进程

```bash
./qwen2_chat Qwen1.5B
# 之后每行输入一条 token id 序列
```

### 4.4 性能 profile

```bash
RKLLM_PROFILE=1 ./qwen2_demo Qwen1.5B 151644 8948 198 2610 525 264 10950 17847 13 151645 151644 872 198
```

重点看 `qkv`、`gate_up`、`down`、`lm_head` 的耗时；`attention`、`silu_mul` 仍在 CPU 上。27 个输入 token、生成 10 个 token 时，decode 参考值约 `4 tok/s` 以上。

### 4.5 输出解码回文字（在 PC 上）

```bash
python3 -c "
from transformers import AutoTokenizer
tkz = AutoTokenizer.from_pretrained('models/qwen1.5b-instruct/Qwen2-1.5B-Instruct')
ids = [108386,6313,104139,109944,100364,103929,101037,11319]  # 替换为实际输出
print(tkz.decode(ids))
"
```

## 5. 用调度器跑文本交互

板端启动 worker：

```bash
./worker_rpc_server Qwen1.5B 0.0.0.0:5001
```

PC 端编译 scheduler：

```bash
cd ~/rk3588-npu
./scripts/setup_python_deps.sh          # 或 conda create -n rk3588 python=3.10
cd scheduler
mkdir -p build && cd build
cmake .. -DSCHEDULER_USE_WORKER_CORE=OFF
cmake --build . -- -j4
```

在 Windows cmd 开隧道（输密码后保持终端不关）：

```bash
ssh -N -g -L 0.0.0.0:5001:127.0.0.1:5001 root@172.28.9.59
```

WSL 里运行，出现 `>` 后直接输入文本：

```bash
cd ~/rk3588-npu/scheduler/build
./scheduler_cli ~/rk3588-npu/models/qwen1.5b-instruct/Qwen2-1.5B-Instruct 172.26.0.1:5001
```

常用命令：`/new`、`/new <system_prompt>`、`/sessions`、`/switch <id>`、`/history`、`/reset`、`/max_tokens <n>`。

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| `GLIBC_2.34 not found` | 进 `/root/22_04_rootfs` chroot 再运行 |
| `librknnrt.so: cannot open shared object file` | 把 `librknnrt.so` 所在目录加进 `LD_LIBRARY_PATH` |
| `failed to allocate handle` / `Too many open files` | `ulimit -n 4096`；仍失败就重启板子，或用 `RKLLM_LM_HEAD_BACKEND=CPU` 排查 |
| `./build-linux.sh` 报"请设置 GCC_COMPILER" | `export GCC_COMPILER=aarch64-linux-gnu` |
| 后台启动后进程立刻退出 | `worker_rpc_server` / `qwen2_chat` 等 stdin，用 `sleep infinity \| ... &` |
| 调度器报 tokenizer 错误 | PC 没装 `transformers`，或模型目录路径不对 |
