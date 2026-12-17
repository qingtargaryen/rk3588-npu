#!/bin/bash
# WSL 侧便捷入口：自动建立 SSH 隧道，然后调用 board1 上的 baseline API。
# 服务端：board1 chroot 内 /root/baseline_api.py，端口 8090。
set -e
PORT=${PORT:-8090}
HOST=${HOST:-board1}

if ! curl -sf --max-time 1 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  ssh -f -N -o ExitOnForwardFailure=yes -L "$PORT:127.0.0.1:$PORT" "$HOST"
  sleep 1
fi

case "${1:-}" in
  health)
    curl -s "http://127.0.0.1:$PORT/health"; echo
    ;;
  run)
    # 用法: benchctl.sh run '{"attn":0,"rope":0,"shard":0,"runs":3,"reps":30,"min_len":256,"skip_restart":true}'
    # 三个优化开关默认全关，分别用 "attn":1 / "rope":1 / "shard":1 打开；兼容旧字段 mode=cpu|npu（=rope）
    curl -s -X POST "http://127.0.0.1:$PORT/run" \
      -H 'Content-Type: application/json' -d "${2:?missing json}"; echo
    ;;
  status)
    if [ -n "${2:-}" ]; then
      curl -s "http://127.0.0.1:$PORT/status?job=$2"
    else
      curl -s "http://127.0.0.1:$PORT/status"
    fi
    echo
    ;;
  jobs)
    curl -s "http://127.0.0.1:$PORT/jobs"; echo
    ;;
  *)
    echo "usage: $0 health|run '<json>'|status [job_id]|jobs" >&2
    exit 1
    ;;
esac
