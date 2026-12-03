# ray_runtime

Ray 接入层：actor 编排、HTTP 网关、客户端与压测工具。推理本身在 `bindings/` + `targets/rk3588/`，这里不加载模型。

## 结构

```text
ray_runtime/
├── rr/
│   ├── common/   ray_common.py  model_spec.py
│   ├── engine/   actors.py
│   ├── server/   serve_worker.py  api_server.py
│   ├── client/   chat.py  chat_client.py  chat_request.py  generate_request.py
│   └── tools/    actor_status.py  stop_worker.py  net_probe.py
│                 bench_pipeline.py  bench_concurrency.py
│                 single_worker_demo.py  chat_log.py
├── assets/       chat_page.html
└── *.py          兼容 shim：保留原来的入口路径
```

顶层 `serve_worker.py`、`api_server.py` 等只是转发到 `rr.*`；文档和板端启动命令可以继续用原路径。

## 运行

```bash
export PYTHONPATH=bindings/python
python3 ray_runtime/serve_worker.py <model_dir> --target pc --device cpu --actor-name pc-full-model
```

`init_ray` 会把本目录补进 Ray actor 的 `PYTHONPATH`，保证 worker 能 import `rr.*`。

## 部署注意

板端同步时必须复制**整个 `ray_runtime/`**（包括 `rr/` 和 `assets/`），只拷顶层 `*.py` 会缺实现和聊天页。

- 启动与参数：[../docs/04-deploy.md](../docs/04-deploy.md)
- 接口与客户端：[../docs/05-api.md](../docs/05-api.md)
- 分布式设计：[../docs/03-distributed.md](../docs/03-distributed.md)
