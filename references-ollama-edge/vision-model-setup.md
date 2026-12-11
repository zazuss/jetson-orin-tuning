---
title: Vision Model Setup — Qwen3.5-4B + mmproj on Jetson Orin
---

# Vision Model Setup: Qwen3.5-4B with mmproj on Jetson Orin

## Goal

Add vision/multimodal capability to Qwen3.5-4B (Q3_K_M, 80K context) running on Jetson Orin Nano 8GB. The model must also be kept permanently in memory for low-latency text inference.

## Model

- Text backbone: `qwen35-4b-q3-80k` (Q3_K_M, 2.07 GB, 80K context, full GPU @ 12.4 tok/s)
- Architecture: Qwen3.5 (image-text-to-text, pipeline: `image-text-to-text`)
- Vision preprocessor: Qwen2VLImageProcessorFast, patch_size=16, temporal_patch_size=2
- MMProj: `mmproj-F16.gguf` (642 MB, from unsloth/Qwen3.5-4B-GGUF)

## Implementation

### 1. Verify Model Is Multimodal

The original Qwen3.5-4B safetensors include:
- `preprocessor_config.json` (image processing params)
- `video_preprocessor_config.json` (video support)
- `config.json` with `image_token_id: 248056`

Ollama's template auto-detects vision support and includes `<|vision_start|><|image_pad|><|vision_end|>` placeholders — the GGUF metadata carries the vision-relevant chat template.

### 2. Download mmproj

```bash
aria2c -x 4 -s 4 \
  'https://hf-mirror.com/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-F16.gguf' \
  -d ~/models/ -o mmproj-qwen35-4b-f16.gguf
```

- Size: 642 MB
- Speed: ~1.3 MiB/s average (behind GFW, hf-mirror)
- Filesize on disk: 642 MB

### 3. Create Vision Model (separate from the text-only model)

The vision encoder adds ~1 GB of GPU memory pressure, so the vision model **cannot** share the same 80K context configuration. Two separate Ollama models are needed:

**Text-only model** (for daily chat, large context):
```bash
FROM /path/to/qwen35-4b-Q3_K_M.gguf
PARAMETER num_ctx 81920
```

**Vision model** (for image analysis, reduced context):
```bash
FROM /path/to/qwen35-4b-Q3_K_M.gguf
ADAPTER /path/to/mmproj-qwen35-4b-f16.gguf
PARAMETER num_ctx 16384
```

The `ADAPTER` directive in the Modelfile pairs the text GGUF with the vision projection file.

```bash
cat > /tmp/Modelfile-vision << 'EOF'
FROM /path/to/qwen35-4b-Q3_K_M.gguf
ADAPTER /path/to/mmproj-qwen35-4b-f16.gguf
TEMPLATE "{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{- end }}
<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
"
PARAMETER stop <|im_start|>
PARAMETER stop <|im_end|>
EOF

ollama create qwen35-4b-vision -f /tmp/Modelfile-vision
```

### 4. 🚀 Breakthrough: Resolve GPU OOM with Unified Memory

**Initial approach**: Reduce GPU layers (`num_gpu 16`) to fit within the 4GB carveout. Works on some boot configurations but not all — the compute graph (~990MB) + text backbone + mmproj can still exceed 4GB.

**Better solution**: Enable `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` in Ollama's environment:

```bash
# Add to the systemd drop-in config (/etc/systemd/system/ollama.service.d/gpu.conf):
Environment="GGML_CUDA_ENABLE_UNIFIED_MEMORY=1"

# Then reload and restart:
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

This allows llama.cpp's CUDA backend to allocate beyond the 4GB carveout by spilling to system RAM via CUDA unified memory. On Jetson Orin's UMA architecture, the performance impact is minimal — far faster than CPU inference.

**With unified memory**, you can run the vision model at **full GPU (24 layers) + 16K ctx**:

Memory breakdown with unified memory:

| Component | Size | Location |
|:---|---:|:---|
| Text backbone (Q3_K_M) | ~2.07 GB | GPU (24 layers) |
| Vision encoder (F16 mmproj) | ~642 MB | GPU |
| Compute buffers | ~990 MB | GPU + spills to RAM |
| KV cache (q4_0, 16K) | ~36 MB | GPU |
| **GPU carveout fit** | **~3.7 GB** | Within 4GB |
| **Overflow via unified mem** | Spills to system RAM | ✅ Works |

**Reference**: Ollama issue #13247 — compute-graph OOM on Jetson Orin. Solution confirmed in comments and independently verified.

**After applying the fix**:
```
load_duration: ~0.6s
total: ~75s per image (encoding + generation)
9.0 tok/s generation speed  (no performance loss)
```

### 5. Test Vision Capability

Ollama requires the `images` field in the chat message, not the OpenAI-style content array:

```python
data = {
    'model': 'qwen35-4b-vision',
    'options': {'num_ctx': 16384, 'num_gpu': 16},
    'messages': [{
        'role': 'user',
        'content': '描述这张图片',
        'images': [base64_encoded_image]
    }]
}
```

**Results** (tested on a mountain landscape photo, 16K px):
```
✅ 图片处理时间: 4.5s
✅ 生成速度: 9.0 tok/s
✅ 正确识别: 多洛米蒂风格山峰、残雪、紫色/粉蓝色天空、灰褐色岩石
```

### 6. Temperature Check During Continuous Inference

Even with the model in memory and GPU 99% under load:
```
gpu@54.2C  cpu@53.8C  tj@54.2C  (idle)
~65°C under full inference load (MAXN_SUPER mode)
```

Well within the 95-105°C TJ Max. No thermal risk.

## Two-Model Architecture

The final setup uses **two Ollama models from the same GGUF**:

| Model | Role | Ctx | GPU | Speed |
|:---|---|:---:|:---:|:---:|
| `qwen35-4b-q3-80k` | Text-only LLM (daily chat) | 80K | 32/32 | 12.4 tok/s |
| `qwen35-4b-vision-opt` | Vision/Image analysis | 16K | 16/32 | 9.0 tok/s |

Both are served via `OLLAMA_KV_CACHE_TYPE=q4_0 ollama serve`. They load on demand (Ollama keeps the last-used model in memory).

## Pitfalls

1. **Vision encoder is F16, not quantized** — The 642 MB mmproj is F16 with no quantization option. It adds significant GPU pressure.
2. **ADAPTER in Modelfile, not FROM** — Some tutorials suggest using FROM twice, but Ollama's correct syntax is `FROM` (text GGUF) + `ADAPTER` (mmproj).
3. **`num_gpu` per-request vs Modelfile** — Setting `num_gpu` in the request options works (doesn't require model rebuild), but setting it in the Modelfile is cleaner for a dedicated vision model.
4. **First request is slow** — ~75s total for first image because it loads the vision encoder tensors. Subsequent same-model requests are faster (encoder already in memory).
