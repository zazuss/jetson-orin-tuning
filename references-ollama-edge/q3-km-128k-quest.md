---
title: Q3_K_M 128K Context — Qwen3.5-4B on Jetson Orin
---

# Q3_K_M 128K Context — Qwen3.5-4B on Jetson Orin

## Goal

Run Qwen3.5-4B with **128K context** on full GPU (24 layers) on Jetson Orin 8GB with 4GB GPU carveout.

## Approach

Use a smaller quantization to free GPU memory for KV cache at 128K.

## Result

### ✅ SUCCESS: Q3_K_M + 128K + Full GPU + Ollama = 10.1 tok/s

**Final approach**: Import Q3_K_M GGUF via Ollama Modelfile (not direct llama-server), serve through Ollama's CUDA-aware runner. The key was that Ollama's scheduler initializes the CUDA context before spawning llama-server — direct llama-server invocation fails to detect GPU.

**Steps that worked**:

```bash
# 1. Create Modelfile
cat > Modelfile << 'EOF'
FROM /path/to/Qwen3.5-4B-Q3_K_M-v2.gguf
TEMPLATE """{{- if .System }}
<|im_start|>system
{{ .System }}<|im_end|>
{{- end }}
<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
"""
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
EOF

# 2. Import to Ollama
ollama create qwen35-4b-q3 -f Modelfile

# 3. Switch to MAXN power mode (critical!)
sudo nvpmodel -m 2    # MAXN_SUPER
sudo jetson_clocks

# 4. Serve with KV cache quantization
OLLAMA_KV_CACHE_TYPE=q4_0 ollama serve
```

**Benchmark** (MAXN_SUPER, 128K ctx, 24 GPU layers):
| Metric | Value |
|:---|---:|
| Prompt processing | 84.1 tok/s |
| Generation | **10.1 tok/s** |
| Model load time | ~6.4s |
| Prompt (25 tok) | 0.3s |
| Generate 200 tok | 19.8s |

**Memory breakdown (confirmed working)**:
| Component | Size |
|:---|---:|
| Model weights (24 layers GPU, Q3_K_M) | ~2.07 GB |
| KV cache (q4_0, 32 layers, 128K) | ~0.58 GB |
| Compute buffers | ~0.50 GB |
| **Total CUDA** | **~3.1 GB** (within 4GB ✅) |

**Speed bottleneck analysis**: Jetson Orin's memory bandwidth (~42 GB/s) is the fundamental limit. Theoretical max at perfect efficiency: 42/2.1 ≈ 20 tok/s. With 128K attention overhead and CUDA kernel dispatch, ~10 tok/s is realistic. The model is fully bandwidth-bound, not compute-bound.

### Other approaches that didn't work

- **llama-quantize re-quantization**: `llama-quantize source.gguf target.gguf Q3_K_M` fails with "requantizing from type q4_K is disabled"
- **Build 139 llama-server**: Crashes on newer GGUF format: `key qwen35.rope.dimension_sections has wrong array length; expected 3, got 4`
- **hf-mirror direct download**: <1 KB/s (curl/wget). aria2c at ~5 MB/s via CDN redirect
- **modelscope**: No Qwen3.5-4B GGUF available

## Status

**✅ COMPLETE** — Q3_K_M + 128K + full GPU runs at 10.1 tok/s. Bottleneck is Jetson's memory bandwidth (~42 GB/s). For higher throughput, consider:
- Switch to a 2B model (half the size → ~20 tok/s expected)
- Reduce context from 128K to 64K (less attention overhead)
- Accept 10 tok/s as the hardware cap for 4B + 128K

## File Locations

- Downloaded Q3_K_M GGUF: `~/.ollama/models/blobs/Qwen3.5-4B-Q3_K_M-v2.gguf`
- Original Q4_K_M GGUF: `~/.ollama/models/blobs/sha256-81fb60c7daa80fc1123380b98970b320ae233409f0f71a72ed7b9b0d62f40490`
