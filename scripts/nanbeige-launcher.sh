#!/usr/bin/env bash
# Nanbeige4.3-3B 投机解码启动器（Jetson Orin Nano 8G 最优配置）
# 实测五场景平均 46.04 t/s（基线无投机 11.3 t/s）
# 用法: nanbeige [up|down|status|bench]
set -u

MAIN=/home/orin/models/Nanbeige-Q4_K_S.gguf
DRAFT=/home/orin/models/Nanbeige-Dflash2-Q4_K_M.gguf
UNIT=nanbeige-spec
PORT=18099
BIN=/home/orin/llama-cpp-v1/build/bin/llama-server

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy="127.0.0.1,localhost"

health() { curl -s --max-time 3 --noproxy '*' "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q ok; }

case "${1:-status}" in
  up)
    for f in "$MAIN" "$DRAFT"; do
      [ -f "$f" ] || { echo "缺文件: $f"; exit 1; }
    done
    systemctl --user stop $UNIT 2>/dev/null
    systemctl --user reset-failed $UNIT 2>/dev/null
    sleep 2
    systemd-run --user --unit=$UNIT --collect \
      -p MemoryHigh=6500M -p MemoryMax=7300M \
      --working-directory=/home/orin/models \
      "$BIN" \
      -m "$MAIN" \
      -md "$DRAFT" \
      --spec-draft-n-max 7 \
      --spec-draft-p-min 0.20 \
      --reasoning-budget 0 \
      -ngld 99 \
      -ngl 99 \
      -c 4096 \
      --cache-type-k q4_0 \
      --cache-type-v q4_0 \
      -t 6 \
      -fa on \
      --host 127.0.0.1 --port $PORT > /dev/null 2>&1
    printf "启动中"
    for i in $(seq 1 40); do
      if health; then echo " 就绪"; echo "地址 http://127.0.0.1:$PORT/v1"; exit 0; fi
      printf "."; sleep 2
    done
    echo " 超时未就绪，查: journalctl --user-unit=$UNIT -n 50"
    exit 1
    ;;
  down)
    systemctl --user stop $UNIT 2>/dev/null
    systemctl --user reset-failed $UNIT 2>/dev/null
    echo "已停止"
    ;;
  status)
    if health; then
      echo "运行中 http://127.0.0.1:$PORT/v1"
      free -m | awk 'NR==2{printf "内存 用 %.0fG / 总 %.0fG\n", $3/1024, $2/1024}'
    else
      echo "未运行"
    fi
    ;;
  bench)
    health || { echo "服务没起，先 nanbeige up"; exit 1; }
    PORT=$PORT /usr/bin/python3 /home/orin/.hermes/cache/scratch/spec_by_content.py
    ;;
  *)
    echo "用法: nanbeige [up|down|status|bench]"
    ;;
esac
