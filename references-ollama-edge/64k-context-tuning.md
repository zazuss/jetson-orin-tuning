# 64K Context Tuning on Qwen3.5-4B Q3_K_M

Session: June 2026 — Jetson Orin Nano Super (8GB, 4GB GPU carveout, MAXN_SUPER)

## Goal

Increase Qwen3.5-4B (Q3_K_M, 2.07GB) text model context from 48K/80K to 64K, as requested.

## Key Constraints

- **GPU carveout**: 4GB hardware limit (~3.5-3.7GB usable CUDA memory)
- **Unified memory**: `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` in systemd override — model weights + KV cache can spill to RAM
- **Compute buffers**: `ggml_gallocr` uses plain `cudaMalloc` — **NOT covered by unified memory**. This is the tightest constraint.
- **KV cache quantization**: `q4_0` active via `OLLAMA_KV_CACHE_TYPE=q4_0`

## The Batch Size Problem

The compute buffer (`ggml_gallocr_reserve_n_impl`) size is determined by `num_batch`, not context size:

| Batch Size | Compute Buffer | 48K Context | 64K Context |
|:---:|---:|:---:|:---:|
| 2048 | ~519 MB | ❌ OOM | ❌ OOM |
| 512  | ~130 MB | ✅ (80K model) | ❌ OOM |
| 256  | ~65 MB  | ✅ | ✅ |

**Root cause**: `OLLAMA_NUM_BATCH=2048` was set in `/etc/systemd/system/ollama.service.d/gpu.conf`, overriding any Modelfile's `num_batch`. The 80K model (`qwen35-4b-q3-80k`) worked because it was tested at 48K context (smaller KV cache leaves room for compute buffer). Going to 64K pushes total GPU memory over the limit.

**Fix**: Set `num_batch 256` in the 64K model's Modelfile. The env var is still set globally (beneficial for DeepSeek API model's prompt processing), but the per-model parameter takes precedence for local models.

## CMA Fragmentation

After repeated model load/unload cycles, CMA pool (256MB) fragments badly:

- Before cleanup: CmaFree = 1,416 kB (1.4 MB)
- After `drop_caches` + `compact_memory`: CmaFree = 6,572 kB (6.4 MB)
- After reboot: CmaFree ≈ 140,000+ kB (full recovery)

Even with unified memory, severely fragmented CMA (~1.4MB) prevented model loading. The recovery sequence (kill llama-server → drop_caches → compact_memory) only partially recovers CMA. Full recovery requires reboot.

## Successful Config

```
Model:         qwen35-4b-q3-64k
Backend:       Ollama (systemd, with GGML_CUDA_ENABLE_UNIFIED_MEMORY=1)
Context:       64K (65536)
Batch:         256
KV Cache:      q4_0
Flash Attn:    on
Threads:       8
GPU Layers:    24/24 (full)
Generation:    ~12.4 tok/s
```

## Modelfile

```
FROM /home/orin/.ollama/models/blobs/sha256-70f03e72fa273bb31653a30771162975cd71fc60b412a170f0342b0e0dd7ce0a
TEMPLATE {{ .Prompt }}
PARAMETER num_ctx 65536
PARAMETER num_predict 0
PARAMETER num_thread 8
PARAMETER temperature 0.2
PARAMETER num_batch 256
```

## Verification

```bash
# Check GPU is actually working during inference
sudo tegrastats &
ollama run qwen35-4b-q3-64k "hello"
kill %1

# Expected tegrastats during inference:
# GR3D_FREQ 99%@[1006]  ← 99% GPU utilization
# EMC_FREQ 32%@3199     ← memory controller at max
# VDD_IN ~19300mW       ← ~19W power draw
```

## Performance Data

| Metric | Value |
|:---|---:|
| Model load (first inference) | ~6s |
| Prompt processing (2 tok) | ~0.2s |
| Thinking tokens | ~200-400 tokens |
| Generation speed (no thinking) | ~12.4 tok/s |
| Total wall time (simple Q) | ~10-16s |
| Total wall time (with thinking) | ~10-20s |
