# golden 基线

固定输入 + greedy，逐 token 比对，用来锁住推理内核的行为。任何重构（抽 core、改算子、换后端）都应先跑这一组。

## 运行

```bash
PYTHON=~/miniconda3/envs/rk3588/bin/python ./tests/golden/run_pc.sh
```

- 使用 `pc_engine`（CPU），不依赖 Ray；
- 解释器必须与 `pc_engine` 的 Python 版本一致；
- 模型权重不在仓库里，需先准备好 `models/qwen1.5b-instruct/Qwen2-1.5B-Instruct/`。

只跑某一组：

```bash
PYTHON=... ./tests/golden/run_pc.sh --case qwen1.5b-greet-1
```

## 更新基线

确认行为变化是有意的时候：

```bash
PYTHON=... ./tests/golden/run_pc.sh --update
```

然后 review `expected.json` 的 diff，不要盲目接受。

## 边界

- 这是 **PC CPU 参考基线**。板端 NPU/INT8、双板 FP16 传递可能有个别 token 差异，不能用它直接判定板端错误。
- 板端与双板验收目前是手工清单，不走这个脚本。
- 只覆盖 Qwen2-1.5B；3B 在 PC 上加载太慢，基线记录在板端。
