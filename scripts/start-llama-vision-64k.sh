#!/bin/bash
# Start llama-server with Qwen3.5 2B vision model (29 tok/s on 25W mode)
# Optimized config verified 2026-07-12
pkill -f "llama-server" 2>/dev/null
sleep 1
# Switch to 25W mode — GPU 306→918 MHz, EMC 2133→3199 MHz
sudo nvpmodel -m 1
/home/orin/llama.cpp/build/bin/llama-server \
  --model /home/orin/models/qwen3.5-2b-q4k_m.gguf \
  --mmproj /home/orin/models/mmproj-Qwen3.5-2B-F16.gguf \
  --host 0.0.0.0 --port 18080 \
  -ngl 99 --mlock \
  --ctx-size 32768 \
  --batch-size 64 --ubatch-size 64 \
  --parallel 1 \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --flash-attn on \
  --fit off
