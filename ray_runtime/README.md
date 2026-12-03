# ray_runtime

Ray 接入层：actor 编排、HTTP 网关、客户端与压测工具。推理本身在 `bindings/` + `worker/`，这里不加载模型。

| 文件 | 作用 |
|---|---|
| `serve_worker.py` | 创建 full 或 distributed actor；切分来自 `rk3588_serve.json` |
| `actors.py` | `FullModel` / `Head` / `Stage` / `Tail` / `DistributedPipeline` |
| `model_spec.py` | 读 `config.json`、`rk3588_serve.json` |
| `ray_common.py` | Ray 初始化、actor 选项、自定义资源 |
| `api_server.py` | OpenAI 兼容 HTTP 网关 |
| `chat.py` / `chat_client.py` / `chat_request.py` | 对话客户端 |
| `generate_request.py` | 绕过 HTTP，直接调 actor |
| `actor_status.py` / `stop_worker.py` | actor 状态与停止 |
| `net_probe.py` | 板间连通性探测 |
| `bench_pipeline.py` / `bench_concurrency.py` | 分阶段 / 并发压测 |

启动与参数：

- [../docs/04-deploy.md](../docs/04-deploy.md)
- 接口与客户端：[../docs/05-api.md](../docs/05-api.md)
- 分布式设计：[../docs/03-distributed.md](../docs/03-distributed.md)

环境变量：`PYTHONPATH` 需同时包含 `bindings/python`（或板端 `/opt/rk3588-ray/python`）和本目录。
