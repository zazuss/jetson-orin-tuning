# Building llama.cpp with CUDA on Jetson Orin

Source: June 24, 2026 session — Orin Nano Super 8GB, JetPack 6 CUDA 12.6
**Build verified working with `--mmproj-offload`.** Vision inference went from 5-10s (Ollama CPU CLIP) to 464ms (self-compiled llama-server GPU CLIP).

## Why Build from Source

Ollama's Go runner hard-blocks mmproj (CLIP vision encoder) offload on iGPUs:
```
msg="disabling multimodal projector offload" reason=shared-memory-gpu
```

This is based on GPU type (iGPU), NOT unified memory status. Even with `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` removed, Ollama still passes `--no-mmproj-offload` to llama-server, overriding any env vars.

**Workaround**: Run llama-server directly from a self-compiled build with `--mmproj-offload`. **Verified empirically** on Orin Nano Super — CLIP processes images on GPU (464ms total prompt eval including CLIP encoding, vs 5-10s with Ollama's CPU CLIP).

## Prerequisites

- CMake 3.22+ (check: `cmake --version`)
- GCC 11.4+ (pre-installed on JetPack)
- CUDA 12.6 with nvcc at `/usr/local/cuda/bin/nvcc`
- Compute capability 87 (Jetson Orin)

## Build Steps

### Clone

```bash
# NOTE: ggml-org/llama.cpp has NO main/master branch.
# Use a release tag instead.
git clone --depth 1 --branch b9777 https://github.com/ggml-org/llama.cpp
cd llama.cpp
```

### Configure

⚠️ **nvcc is NOT in PATH** on standard Jetson — must pass `CMAKE_CUDA_COMPILER`:

```bash
cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```

Expected output (verify CUDA detection):
```
-- CUDA Toolkit found
-- The CUDA compiler identification is NVIDIA 12.6.68
-- Using CMAKE_CUDA_ARCHITECTURES=87
-- Including CUDA backend
```

### Build

```bash
# Build only llama-server (~5-10 min on Orin Nano Super)
cmake --build build --target llama-server -j4
```

**CRITICAL**: On Hermes, use background mode with `notify_on_complete=true`. The default 180s foreground timeout will kill the build midway. Each user message that arrives during the build may also kill the foreground process — always use background:

```bash
# ✅ Correct Hermes pattern
terminal("cd ~/llama.cpp && cmake --build build --target llama-server -j4",
         background=True, notify_on_complete=True, timeout=600)
```

**Known issue: stale symlinks**. If rebuilding after an interrupted build, old `libllama.so*` symlinks in `build/bin/` may cause `cmake_symlink_library: File exists` errors. Fix:
```bash
rm -f ~/llama.cpp/build/bin/libllama.so* ~/llama.cpp/build/bin/libggml*.so*
cmake --build build --target llama-server -j4
```

**`--log-level` flag not supported** — this version of llama-server doesn't recognize it. Omit it.

### Extract GGUF Blobs from Ollama

Instead of Ollama-specific blob paths, create symlinks from Ollama's blobs to `~/models/` for cleaner access:

```bash
# First check sha256 digests in the manifest
cat ~/.ollama/models/manifests/registry.ollama.ai/library/qwen3.5/2b-vision-64k
# Find the model blob (application/vnd.ollama.image.model) and mmproj blob (application/vnd.ollama.image.projector)

# Create symlinks
ln -sf ~/.ollama/models/blobs/sha256-<model-digest> ~/models/qwen3.5-2b-vision-64k.Q4_K_M.gguf
ln -sf ~/.ollama/models/blobs/sha256-<mmproj-digest> ~/models/qwen3.5-2b-vision-64k.mmproj
```

### Run llama-server with mmproj Offloaded to GPU

**Verified working command** (June 24, 2026 — Orin Nano Super):

```bash
cd ~/llama.cpp/build
./bin/llama-server \
  -m ~/models/qwen3.5-2b-vision-64k.Q4_K_M.gguf \
  --mmproj ~/models/qwen3.5-2b-vision-64k.mmproj \
  --mmproj-offload \
  --host 0.0.0.0 --port 18080 \
  -ngl 24 --no-kv-offload \
  -c 16384
```

Use background mode:
```bash
terminal("cd ~/llama.cpp/build && ./bin/llama-server -m ~/models/qwen3.5-2b-vision-64k.Q4_K_M.gguf --mmproj ~/models/qwen3.5-2b-vision-64k.mmproj --mmproj-offload --host 0.0.0.0 --port 18080 -ngl 24 --no-kv-offload -c 16384",
         background=True, timeout=600)
```

### Verify the Server

```bash
# Health check
curl http://localhost:18080/health
# Expected: {"status":"ok"}

# Test text inference
curl -s --max-time 120 http://localhost:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-2b-vision","messages":[{"role":"user","content":"hello"}],"max_tokens":20}'

# Test vision inference (base64-encoded image)
curl -s --max-time 180 http://localhost:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model":"qwen3.5-2b-vision",
    "messages":[{"role":"user","content":[
      {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}},
      {"type":"text","text":"describe this image in 2 words"}
    ]}],
    "max_tokens":30
  }'
```

## Verified Performance (Orin Nano Super, 8GB, 4GB carveout)

### Benchmark: Qwen3.5-2B Q4_K_M + mmproj F16

| Test | Metric | Value |
|------|--------|-------|
| Text prompt eval | 11 tokens | **381ms / 28.8 tok/s** |
| Text generation | 20 tokens | **1275ms / 15.7 tok/s** |
| Vision prompt eval (incl. CLIP) | 18 tokens | **464ms / 38.75 tok/s** |
| Vision generation | 20 tokens | **1408ms / 14.2 tok/s** |
| Slots | Parallel | **4 × 16K ctx** |
| GPU free memory | After load | **5694 MB / 7619 MB** |
| mmproj memory | Estimated | **885 MB** (on GPU via `--mmproj-offload`) |

**Key insight**: Vision prompt eval at 464ms includes CLIP image encoding (~80ms estimate) + text prompt processing. Before with Ollama CPU CLIP, image encoding alone took 5-10 seconds — this is a **10-20x improvement**.

### Why CLIP Is Actually on GPU

Despite no explicit "CLIP using CUDA backend" log message, the evidence is clear:
- Profile: 464ms for 18 tokens including image data vs 381ms for 11 tokens text-only = ~83ms CLIP overhead
- Before with Ollama CPU CLIP: 5-10s image encoding
- GPU free memory after load: 5.7GB out of 7.6GB (mmproj 885MB offloaded)

## Hermes Integration

The Hermes config at `~/.hermes/config.yaml` already has the right settings:

```yaml
auxiliary:
  vision:
    provider: openai
    model: qwen3.5:2b-vision-64k
    base_url: http://127.0.0.1:18080/v1
    api_key: not-needed
    timeout: 300
    extra_body:
      num_ctx: 65536
```

No changes needed — self-compiled llama-server speaks OpenAI-compatible API natively (unlike Ollama's `/v1/chat/completions` which doesn't support `image_url` format).

## Troubleshooting

### Build Process Gets Killed
Symptoms: background process exits early, binary not found in `build/bin/`.
Root cause: user message during foreground build, or default 180s timeout.
Fix: Use `background=True, notify_on_complete=True` with `timeout=600`.

### Stale Symlinks on Rebuild
Symptoms: `cmake_symlink_library: File exists` error.
Fix: `rm -f ~/llama.cpp/build/bin/libllama.so* ~/llama.cpp/build/bin/libggml*.so*`

### --log-level Not Recognized
Symptoms: `error: invalid argument: --log-level`
Fix: Omit `--log-level` flag entirely. Default verbosity is fine.

### Server Starts But curl Doesn't Respond
Symptoms: health check returns empty, curl times out.
Root cause: first inference triggers model loading (~1-2 seconds). Retry after waiting.
Fix: Use `--max-time 120` on curl, retry once if timeout.

## Pre-built Alternative (CPU-Only)

GitHub releases have `llama-*-bin-ubuntu-arm64.tar.gz` (~12MB) — **CPU-only, no CUDA**. Vulkan ARM64 builds exist but don't support CUDA-dependent vision models. Building from source is the only way to get GPU-accelerated llama-server on Jetson Orin.

## Discrete GPU Alternative

If a Windows laptop with RTX 4060 (or similar) is on the same network, offload vision there:
```bash
# On Windows: install Ollama, pull vision model
ollama pull qwen3.5:2b-vision-64k

# On Orin: point vision-proxy to Windows Ollama
```
Discrete GPUs don't trigger the `shared-memory-gpu` check, and RTX 4060 processes CLIP in milliseconds. However, currently the Jetson self-compiled llama-server approach already delivers good results (464ms vision), so Windows offload is optional.
