# bindings

Python ↔ C++ 推理执行器的桥接。对上层暴露统一接口，不把 Python 逻辑放进 `targets/rk3588/` 或 `targets/pc/`。

```text
bindings/python/runtime/
├── __init__.py        create_engine / GenerateResult
└── engine.py          统一适配器（load / generate / 分段接口 / KV 快照）

bindings/src/
├── pc_engine_module.cpp       → pc_engine*.so
└── rk3588_engine_module.cpp   → rk3588_engine.so
```

## 构建

```bash
# PC
cmake -S bindings -B bindings/build
cmake --build bindings/build -j4

# rk3588（交叉）
cmake -S bindings -B bindings/build-rk3588 \
  -DBUILD_PC_PYTHON=OFF -DBUILD_RK3588_PYTHON=ON ...
```

完整参数与手工交叉编译命令见 [../docs/04-deploy.md](../docs/04-deploy.md)。

## 接口

```python
from runtime import create_engine

engine = create_engine("pc")        # 或 "rk3588"
engine.load(model_dir, device="cpu", layer_begin=0, layer_end=-1,
            include_embedding=True, include_final_norm_and_head=True, config=None)
engine.generate(input_ids, max_new_tokens=...)
engine.tokens_to_hidden(ids)
engine.hidden_forward(hidden_f16, seq, pos_base)
engine.hidden_to_token(hidden_f16, seq, pos_base)
engine.destroy()
```

`device` 语义：

- `pc`：`cpu` / `gpu` / `auto`
- `rk3588`：`npu` / `auto` / `single` / `sharded` / `npu_single` / `npu_sharded`

内核结构见 [../docs/02-architecture.md](../docs/02-architecture.md)。
