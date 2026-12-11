---
title: Ollama `--no-kv-offload` Status
---

# Status of `--no-kv-offload` in Ollama

As of Ollama v0.30.10 (June 17, 2026), there is no official way to keep KV cache on CPU while running model weights on GPU.

## Relevant GitHub Activity

### PR #9751: "Add --no-kv-offload parameter" (OPEN)
https://github.com/ollama/ollama/pull/9751

- Proposed env var: `OLLAMA_NO_KV_OFFLOAD=1`
- Requires `OLLAMA_FLASH_ATTENTION=1` to work
- Works with `OLLAMA_NEW_ENGINE=0` (old engine), fails with new engine
- Ollama maintainer Jesse Gross: "the niche 'weights fit in VRAM, cache does not' is worthwhile enough to target"
- **Not merged as of v0.30.10**

### PR #7274: "Add Environment Variable For Row Split and No KV Offload" (CLOSED, NOT MERGED)
- Similar goal but closed without merging

### Issue #9750: "prefer offloading model layers over kv cache" (OPEN)
- Reports 2hr → 35min improvement with `--no-kv-offload` on 32B model + 128K ctx

## Practical Alternative

`OLLAMA_KV_CACHE_TYPE=q4_0` shrinks KV cache by 75%, effectively achieving the same goal for the GPU — KV cache footprint becomes negligible (~35MB at 16K ctx), leaving full GPU capacity for weights.

## Raw llama.cpp Alternative

Both `llama.cpp/build/bin/llama-server` and `llama-cpp-turboquant/build/bin/llama-server` support `--no-kv-offload` (`-nkvo`). However, they cannot load Qwen3.5 VL GGUF (custom architecture). Use only for standard (non-VL) models.
