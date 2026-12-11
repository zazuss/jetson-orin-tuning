# Jetson Orin Inference Benchmarks

## Platform: Jetson Orin Nano Super (8GB)

| Component | Spec |
|---|---|
| RAM | 8GB LPDDR5 (shared CPU+GPU, UMA) |
| Bandwidth | 51.2 GB/s theoretical |
| GPU Carveout | 4GB (CUDA usable ~3.5-3.7 GB) |
| CUDA Cores | 1024 @ 1.0 GHz |
| Power Mode | MAXN_SUPER (nvpmodel -m 2 + jetson_clocks) |
| LLM Backend | Ollama (llama.cpp) |
| Unified Memory | GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 |
| Flash Attention | Enabled via GGML_CUDA_FORCE_MMQ=1 |

## Dense Models

### Qwen3.5-4B (Alibaba, 2026)
| Quant | File Size | Max Ctx | Speed | Notes |
|---|---|---|---|---|
| Q3_K_M | 2.07 GB | 64K | 12.3 tok/s | ✅ Works. batch=256 required |
| Q3_K_M | 2.07 GB | 80K | — | ❌ OOM |
| Q4_K_M | 3.2 GB | — | — | ❌ cudaMalloc failed (exceeds carveout) |
| Q3_K_M + batch=512 | 2.07 GB | 64K | 12.3 tok/s | ⚠️ Works after fresh Ollama restart (CMA avoidance) |

### Ministral 3 3B (Mistral, 2025)
Architecture: `mistral3`, 3.4B params, 3072 embed dim, vision-capable (0.4B encoder)

| Quant | File Size | Max Ctx | Speed | Compute Buffer | Notes |
|---|---|---|---|---|---|
| Q4_K_M | 2.0 GB | 8K | ~20 tok/s | ~245 MB | ✅ |
| Q4_K_M | 2.0 GB | **32K** | **20.0 tok/s** | 981 MB | ✅ **Sweet spot** |
| Q4_K_M | 2.0 GB | 34K | — | ~1.03 GB | ❌ OOM |
| Q4_K_M | 2.0 GB | 36K | — | 1.10 GB | ❌ OOM |
| Q4_K_M | 2.0 GB | 40K | — | 1.22 GB | ❌ OOM |
| Q4_K_M | 2.0 GB | 48K | — | 1.47 GB | ❌ OOM |
| Q4_K_M | 2.0 GB | 64K | — | 1.96 GB | ❌ OOM |

Key: Compute buffer for `mistral3` ≈ 30.7 KB per context token (device-local CUDA memory)
GGML_CUDA_FORCE_MMQ=1 is **required** for mistral3 at >8K context

### Qwen3.5-2B (Alibaba, 2026)
| Quant | File Size | Max Ctx | Speed | Notes |
|---|---|---|---|---|
| Q4_K_M | 1.9 GB | 64K+ | **28.8 tok/s** | ✅ Fast but "too dumb" |

### Phi-4-mini 3.8B (Microsoft, 2025)
| Quant | File Size | Notes |
|---|---|---|
| Q4_K_M | 2.49 GB | ~12-13 tok/s estimated |
| Q3_K_M | 2.12 GB | ~14 tok/s estimated |
| IQ4_XS | 2.22 GB | — |
| Q2_K | 1.68 GB | Very low quality |

### Gemma 3 4B (Google, 2025)
| Quant | File Size | Notes |
|---|---|---|
| Q4_K_M | 2.3 GB | — |
| Q3_K_M | 2.0 GB | — |
| Q2_K | 1.6 GB | — |

## MoE Models (Not Runnable on 8GB)

### Qwen3.5-35B-A3B (35B total, 3B active)
| Quant | File Size | Notes |
|---|---|---|
| IQ1_M | 9.42 GB | ❌ Too big for 8GB |
| Q2_K | 13.51 GB | — |
| Q4_K_M | 22.29 GB | — |

## Speed vs Quality Trade-off

```
Speed (tok/s)
30 ┤ Qwen3.5-2B (28.8)
   │
25 ┤
   │
20 ┤ Ministral 3B (20.0)  ← sweet spot
   │
15 ┤
   │
10 ┤ Qwen3.5-4B (12.3)
   └─────────────────────────
      2B      3B      4B
           Model Size
```

## Key Takeaways
1. **Bandwidth bound**: 51.2 GB/s limits all models. 4B at Q3_K_M maxes at 12 tok/s.
2. **3B is the sweet spot**: Ministral 3B at 20 tok/s beats both 2B quality and 4B speed.
3. **Compute buffer ≠ KV cache**: The compute buffer is a separate CUDA allocation that scales with context. It's architecture-dependent (mistral3 ≈ 2× qwen2).
4. **No CMA dependency**: Model loading uses CUDA carveout + unified memory; CMA fragmentation is irrelevant.
