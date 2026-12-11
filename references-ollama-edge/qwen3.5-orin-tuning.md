---
title: Qwen3.5 4B Tuning on Jetson Orin Nano
---

# Qwen3.5 4B Tuning — Jetson Orin Nano (8GB RAM, 4GB GPU)

## Platform Specs

- Device: Jetson Orin Nano (arm64)
- RAM: 8GB (UMA)
- GPU Carveout: 4GB (hard limit, `/boot/tegra234-carveouts.dtbo`)
- CUDA: 12.6
- Ollama: 0.30.0
- Operator: local single user, WeChat iLink communication

## Model

- GGUF: `qwen3.5:4b` (Q4_K_M, 3.4GB, VL version with vision + thinking)
- Architecture: Qwen3.5 (custom — Ollama-only, raw llama.cpp cannot load)
- Parameters: 4.7B
- Context Length (theoretical): 262K

## Tuning Progression

### Phase 1: Raw llama.cpp (FAILED)
- `~/llama-cpp-turboquant/build/bin/llama-server`: GGML_ASSERT crash on model load
- `~/llama.cpp/build/bin/llama-server`: `check_tensor_dims` failure (doesn't know Qwen3.5 VL architecture)
- **Lesson**: Qwen3.5 VL GGUF is Ollama-only.

### Phase 2: Default Ollama (OOM)
- `ollama run qwen3.5:4b` (no params): OOM, all 24 layers tried to load on GPU
- `num_gpu 16 + 8K ctx`: Worked, ~7.6 tok/s
- `num_gpu 12 + 8K ctx`: Worked, ~5 tok/s (slower with more CPU layers)
- `num_gpu 16 + 16K ctx`: OOM (KV cache in fp16 too large)

### Phase 3: KV Cache Quantization (WIN)
- `OLLAMA_KV_CACHE_TYPE=q4_0 + num_gpu 99 + ctx 16384`:
  - Load: 766ms
  - Prompt eval: 54 tok/s
  - Generation: **22.87 tok/s** (3x improvement)
  - Full GPU, no OOM ✅

### Phase 4: Pushing Limits
- 32K ctx: OOM on compute buffer (64MB cudaMalloc), not KV cache
- 24K ctx: Also OOM on compute buffer
- 2B model: Stable at 32K+ with q4_0, full GPU

## Key Commands

```bash
# Create q4_0 modelfile with 16K context
cat > /tmp/Modelfile.q4 << 'EOF'
FROM qwen3.5:4b
PARAMETER num_gpu 99
PARAMETER num_ctx 16384
PARAMETER num_batch 64
PARAMETER temperature 0.7
EOF

ollama create qwen3.5:4b-q4-16k -f /tmp/Modelfile.q4

# Test
OLLAMA_KV_CACHE_TYPE=q4_0 ollama run qwen3.5:4b-q4-16k --think=false --verbose "1+1="
```

## Ollama Modelfiles Created

- `qwen3.5:4b-gpu` — num_gpu 99, num_ctx 4096 (original working config)
- `qwen3.5:4b-q4-16k` — num_gpu 99, num_ctx 16384 (best result)
- `qwen3.5:4b-q4-32k` — num_gpu 99, num_ctx 32768 (OOM on compute buffer)
- `qwen3.5:2b-q4-64k` — num_gpu 99, num_ctx 65536 (2B model, works)
