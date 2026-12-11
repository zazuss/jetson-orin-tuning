# Jetson Orin Build & Optimization Guide

Building and running llama.cpp on NVIDIA Jetson Orin (arm64, Tegra SoC).

## Platform Characteristics

- **Architecture**: aarch64 (arm64) — CUDA compilation is **much slower** than x86_64
- **Memory**: Unified 8GB shared between CPU + GPU (no dedicated VRAM)
- **GPU carveout**: **4GB** hardware limit (configured via `/boot/tegra234-carveouts.dtbo`, `nv-auto-config`). NOT ~380MB — the default carveout on Orin Nano is 4GB, confirmed via `nvidia-smi` showing ~3.5-4GB usable CUDA. **Hardware-fixed** via tegra234-carveouts.dtbo at the kernel/DRM level — the carveout itself cannot be changed through software configuration.
- **⚠️ Bypassing the 4GB carveout with CUDA Unified Memory**: While the carveout is hardware-fixed, `ggml` (Ollama/llama.cpp) supports `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`, an environment variable enabling CUDA Managed Memory. When set, CUDA can allocate **beyond the 4GB carveout**, using system RAM as a backing store with on-demand GPU page-faulting. Set this when the model + KV cache + compute buffers exceed ~3.5-4GB usable GPU memory (e.g., vision VL models with large mmproj, or full-GPU models at >16K context).
  ```bash
  export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1
  ollama serve
  ```
  **Persist across reboots** (systemd override):
  ```bash
  sudo mkdir -p /etc/systemd/system/ollama.service.d
  printf '[Service]\\nEnvironment=GGML_CUDA_ENABLE_UNIFIED_MEMORY=1\\n' | sudo tee /etc/systemd/system/ollama.service.d/override.conf
  sudo systemctl daemon-reload && sudo systemctl restart ollama
  ```
  **Pitfall:** Systemd does not source `/etc/environment` or shell profiles — always use `override.conf` for daemon env vars.
  **Verify:** Model loads without OOM where it previously failed; tegrastats shows GR3D_FREQ 99% as normal.

  **⚠️ CRITICAL LIMITATION: Compute buffers bypass unified memory.**  
  `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` enables `cudaMallocManaged` for **tensor data** (model weights, KV cache) only. The `ggml_gallocr` **compute buffers** (scratch space for computation graphs) use `cudaMalloc` (device-local), strictly limited to the GPU carveout (~3.5 GB usable). These scale with `num_batch`:

  | `num_batch` | Compute Buffer | Outcome |
  |-----------|---------------|---------|
  | 256 | ~260 MB | ✅ Fits |
  | 512 | ~495 MB | ⚠️ Clean CMA required |
  | 1024 | ~1.04 GB | ❌ OOM (carveout exceeded) |
  | 2048 | ~2.07 GB | ❌ OOM |

  When you see `cudaMalloc failed: out of memory` / `ggml_gallocr_reserve_n_impl` despite `cudaMemGetInfo` showing 5+ GB free, **this is the reason** — the API reports unified memory totals, but compute buffers are restricted to the carveout.

- **UMA shared memory**: System RAM beyond the 4GB carveout is accessible for CPU-only layers (model layers offloaded to CPU run via ARM cores). GPU can access system RAM via UMA but at much lower bandwidth.

## Model Selection Guide for Jetson Orin Nano Super (8GB, 4GB Carveout)

This guide helps choose the right model. Based on extensive empirical testing with Qwen3.5 family on Orin Nano Super (51.2 GB/s bandwidth, ~3.5 GB usable CUDA).

### ⚠️ Architecture Preference: Prefer Modern Models

**User preference: Qwen2.5 (June 2024) is significantly outdated compared to Qwen3.5 (May 2026).** The architecture gap is substantial — Qwen3.5 introduces thinking mode (extended CoT), modern attention mechanisms, and better tokenizer. When choosing between older and newer architectures, **always prefer the newer generation** even if smaller (e.g., 3B 2025+ models > 3B 2024 models).

### The "Valley of Death"

There is a **valley of death** between 2B and 7B models on this hardware:

- **2B models**: 25-28 tok/s ✅ fast, but "too dumb" for real reasoning work
- **3B models**: 16-18 tok/s ✅ **sweet spot** — smart enough, fast enough
- **4B models**: 12-13 tok/s ❌ feels slow; bandwidth-limited bottleneck (GPU 99%, memory 32%)
- **7B models**: 6-8 tok/s ❌ unusably slow on Nano Super (need NX/AGX with 105+ GB/s)

**Physical ceiling**: 51.2 GB/s LPDDR5 bandwidth. A 4B model at Q3_K_M (2.07 GB) takes minimum 2.07/51.2 = ~25 ms/token even at 100% efficiency. At 40-50% real-world GPU utilization, ~12 tok/s is the ceiling, not a tuning problem.

### MoE Models (35B-A3B Class) — Too Big for 8GB

Qwen3.5-35B-A3B (Mixture of Experts, 35B total params, 3B active per token) was evaluated:
- **Smallest quant**: IQ1_M = **9.42 GB** (extremely low quality, not recommended)
- **Usable quant**: Q2_K = **13.51 GB**
- **Verdict**: Even the smallest quant exceeds total 8GB RAM. **MoE models with 35B+ total params cannot fit on Orin Nano 8GB.**
- Future MoE models with ~7B total / 3B active (e.g., Llama 4 Scout at 17B-A3.5B) may fit at low quants.

### Modern Architecture Comparison (2025–2026 Models)

| Model | Year | Arch | Q3_K_M Size | Q4_K_M Size | Est. Speed (Q4) | Notes |
|-------|------|------|-------------|-------------|----------------|-------|
| **Ministral 3B** 🥇 | 2025 | Mistral (3.3B) | 1.7 GB | 2.0 GB | **~16-18 tok/s** | Mistral efficient arch; top daily-driver pick |
| **Qwen3.5-4B** | 2026 | Qwen35 (SSM+attn hybrid) | 2.07 GB | 3.2 GB* | ~12-13 tok/s | *Q4 OOM on 4GB carveout |
| **Phi-4-mini** | 2025 | MSFT Phi (3.8B) | 2.12 GB | 2.49 GB | ~12-13 tok/s | Solid quality, slightly larger |
| **Gemma 3 4B** | 2025 | Google (4B) | 2.0 GB | 2.3 GB | ~13-14 tok/s | Modern Google arch |
| **Llama 3.2 3B** | 2024 | Meta (3B) | — | 1.8 GB | ~16-18 tok/s | Older but proven |
| **Qwen3.5-2B** | 2026 | Qwen35 (2B) | — | 1.9 GB | **28 tok/s** | Fast but limited reasoning |

### Decision Tree

```
用户说"这模型笨"？
├── 当前是 2B → 换 现代3B (Ministral 3B / Llama 3.2 3B Q4_K_M, ~16-18 tok/s)
│   └── 避坑: 别推荐 Qwen2.5-3B → 用户嫌架构太旧
├── 当前是 3B → 换 4B Q3_K_M (~12 tok/s，慢一档但更聪明)
└── 当前是 4B → 已是天花板，上 IQ3_S 量化也只能到 ~15 tok/s

用户说"速度慢"？
├── 当前 <10 tok/s → 降一档模型大小
├── 当前 10-15 tok/s → 换小模型或降量化 (Q3→Q2/IQ3)
└── 目标 >20 tok/s → 只能用 2B 或更小

用户说"两个都嫌"（2B太笨、4B太慢）？
└── → 现代 3B Q4_K_M (Ministral 3B / Llama 3.2 3B) 是唯一解

用户说"架构太旧"（拒绝 Qwen2.5）？
└── → 优先 2025+ 模型: Ministral 3B, Qwen3.5 体系, Phi-4-mini, Gemma 3
```

### Recommended Models by Use Case

| Use Case | Model | Quant | Size | Est. Speed | Why |
|----------|-------|-------|------|-----------|-----|
| **Daily driver** 🥇 | **Ministral 3B** (Mistral 2025) | Q3_K_M / Q4_K_M | 1.7–2.0 GB | **~16-18 tok/s** | Modern 2025 arch, 3.3B params, very efficient |
| **Daily driver alt** | Llama 3.2 3B | Q4_K_M | ~1.8 GB | ~16-18 tok/s | Older (2024) but proven, fast Q4 |
| **Fast text** ⚡ | Qwen3.5-2B | Q4_K_M | ~1.9 GB | **28 tok/s** | Blazing fast, limited reasoning |
| **Vision tasks** 🖼️ | Qwen3.5-2B (vision) | Q4_K_M | ~2.0 GB + mmproj | **~28 tok/s** | Full vision on GPU, 64K ctx |
| **Heavy reasoning** 🧠 | Qwen3.5-4B + thinking | Q3_K_M | ~2.07 GB | ~6-8 tok/s | Thinking mode halves throughput |
| **Context heavy** 📚 | Qwen3.5-2B | Q4_K_M | ~1.9 GB | 28 tok/s | 64K+ ctx with zero slowdown |
| **Avoid** ❌ | Qwen2.5 family (all sizes) | — | — | — | User explicitly considers architecture outdated |

### Quantization Strategy by GPU Memory

Available CUDA memory (after carveout overhead): ~3.5 GB usable

| Model | Q4_K_M | Q3_K_M | IQ3_S / Q2_K |
|-------|--------|--------|-------------|
| 2B (1.9 GB) | ✅ 28 tok/s | ✅ ~30 tok/s | Overkill — quality loss not worth it |
| 3B (~1.8 GB) | ✅ **Sweet spot** | ✅ Also works | Not needed — Q4_K_M fits |
| 4B (~2.3 GB) | ⚠️ OOM on compute buf | ✅ 12 tok/s | IQ3_S ~15 tok/s (barely fits) |
| 7B (~4.1 GB) | ❌ OOM | ❌ OOM (3.1 GB) | IQ3_S ~10 tok/s (3.0 GB, may work with UM) |

**Rule**: Always prefer the highest quantization that fits. Q4_K_M is almost always faster than Q3_K_M despite larger size (4-bit dequantization is GPU-native; 3-bit needs complex unpacking that saturates compute units).

### Optimization Checklist (in order of impact)

When a model is too slow, try in this order — test after each:

1. ✅ **Check `sudo jetson_clocks` is running** — GPU can idle at 306MHz (1/3 of max 1020MHz). Run once to lock max clocks. Symptoms: prompt eval drops from ~37 tok/s to ~15 tok/s.
2. ✅ **Disable thinking** (`--think=false` on Qwen3.5) — biggest single gain, up to 2× speed
3. ✅ **Use Q4_K_M instead of Q3_K_M** — counter-intuitively faster on Jetson GPU
4. ✅ **Reduce context** (64K → 32K shrinks KV cache, leaves room for compute buffers)
5. ✅ **Enable flash attention** (`flash_attn=true`) — ~2-3% gain on Nano, bigger on NX/AGX
6. ✅ **Check `num_thread=6`** (not 8 — 6-core Orin oversubscribed at 8 threads)
7. ⚠️ Increase batch size — marginal or no decode gain, OOM risk on compute buffers
8. ❌ CPU inference — user explicitly forbids

### CMA Fragmentation (Critical Blocker)

CMA (Contiguous Memory Allocator) is a **256 MB pool** used for physically-contiguous GPU device allocations (`cudaMalloc`). After repeated model loads/unloads it fragments badly:

- Clean boot: ~250 MB free
- After normal usage: **1–6 MB free** — model loading becomes unreliable
- `drop_caches` + `compact_memory` only recovers 2–6 MB (marginal)

Symptoms: `cudaMalloc failed: out of memory` on system with 5+ GB free memory.

**Partial recovery** (without reboot):
```bash
sudo systemctl stop ollama.service
pkill -9 -f llama-server; sleep 2
sudo sh -c 'sync && echo 3 > /proc/sys/vm/drop_caches && echo 1 > /proc/sys/vm/compact_memory'
sudo systemctl start ollama.service
```

**Full recovery** requires reboot. This is the only reliable fix.

**Prevention:** Avoid sequential model load failures (each failed load fragments CMA further). Prefer `ollama stop <model>` over abrupt kills. Restart ollama between batch-size experiments.

### Bonsai 27B (Gated Delta Net) on Orin Nano — Workaround

**Model**: `Bonsai-27B-Q1_0.gguf` (3.6 GB, Q1_0 extreme quant, ~27B params, Gated Delta Net architecture)

**Symptom**: `NvMapMemAllocInternalTagged: 1075072515 error 12` on startup. The GDN architecture's fused weight tensor (~1.075 GB) exceeds the 1 GB NvMap contiguous allocation limit (CVE-2025-33177). Full GPU offload fails regardless of carveout size.

**Root cause**: The GDN architecture stores fused tensors that llama.cpp's CUDA backend tries to allocate as a single `cudaMalloc` block. Even though the 4 GB carveout has enough total free memory, the single contiguous allocation exceeds 1 GB — hitting the NvMap security patch limit.

**Workaround**: Partial GPU offload with `-ngl 1 --no-mmap`. The fused GDN tensor is auto-fallbacked to CPU (llama.cpp logs `fused Gated Delta Net (chunked) not supported, set to disabled`), while the remaining non-GDN layers use GPU as normal:

```bash
~/llama.cpp/build/bin/llama-server \
  -m ~/models/Bonsai-27B-Q1_0.gguf \
  -ngl 1 --no-mmap \
  -t 4 -c 2048
```

**Performance** (Orin Nano Super, 8GB, verified working):
| Metric | Value |
|--------|-------|
| Model load | Successful (GPU layer 0, GDN tensor on CPU) |
| Prompt processing | ~0.57 tok/s |
| Text generation | ~0.72 tok/s |
| GPU utilization (tegrastats) | Low — GDN on CPU is the bottleneck |

**This is slow but functional.** The 27B model runs at <1 tok/s because the GDN layers (most of the compute) run on CPU. For usable speed, run on a Windows PC with RTX 4060 via SSH (192.168.1.111), where the 1 GB NvMap limit does not apply.

Do NOT try `-ngl 2+` — more layers don't help since the GDN tensor is what fails. `--no-mmap` is required to avoid mmap-based allocation that also hits NvMap. The NvMap `error 12` log messages during startup are benign when followed by `model loaded` / `server is listening`.

### CUDA & Toolkit Info

- **CUDA**: Jetson Orin uses sm_87 architecture
- **CUDA Toolkit**: At `/usr/local/cuda-12.6/` (may vary)
- **CMake**: CUDA compiler detection is extremely slow on arm64

## Building with CUDA: CMake Cache Workaround

On Jetson, `cmake -DLLAMA_CUDA=ON` hangs for minutes during `enable_language(CUDA)`. **Workaround**: pre-populate CMakeCache.txt with CUDA variables before running cmake.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp && mkdir -p build && cd build

cat > CMakeCache.txt << 'CUDAEOF'
CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=87
CMAKE_CUDA_COMPILER:STRING=/usr/local/cuda-12.6/bin/nvcc
CMAKE_CUDA_FLAGS:STRING=
CMAKE_CUDA_FLAGS_RELEASE:STRING=-O3 -DNDEBUG
CUDAToolkit_BIN_DIR:PATH=/usr/local/cuda/bin
CUDAToolkit_NVCC_EXECUTABLE:FILEPATH=/usr/local/cuda/bin/nvcc
CUDA_CUDART:FILEPATH=/usr/local/cuda/lib64/libcudart.so
CUDA_cuda_driver_LIBRARY:FILEPATH=/usr/lib/aarch64-linux-gnu/libcuda.so
CUDA_cublas_LIBRARY:FILEPATH=/usr/local/cuda/lib64/libcublas.so
CUDA_cublasLt_LIBRARY:FILEPATH=/usr/local/cuda/lib64/libcublasLt.so
CUDA_cudart_LIBRARY:FILEPATH=/usr/local/cuda/lib64/libcudart.so
GGML_CUDA:BOOL=ON
GGML_CUDA_FA:BOOL=ON
GGML_CUDA_GRAPHS:BOOL=ON
LLAMA_CUDA_FORCE_MMQ:UNINITIALIZED=ON
CUDAEOF

cmake .. -DLLAMA_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF
```

## Slow CUDA Compilation

CUDA `.cu` files take **several minutes each** on Jetson arm64 — the user should be informed of the expected wait when starting a build. Use background mode + notify_on_complete rather than blocking. Strategies:

1. **Background build** — use `terminal(background=True, notify_on_complete=True, timeout=1800)` for llama-server
2. **Single-thread remaining CUDA files** if parallel build times out:
   ```bash
   make -j1 ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/mmq.cu.o
   make -j1 ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/mmvq.cu.o
   # ... then link
   make -j1 llama-server
   ```
3. **Build only llama-server**: `make -j2 llama-server`

## Memory Bandwidth: Orin Nano Super vs Orin NX/AGX

Orin Nano uses a **64-bit LPDDR5** memory bus. The maximum EMC frequency on Orin Nano Super is 3.199 GHz, giving:

- Data rate: 3.2 GHz × 2 = **6.4 GT/s**
- Bandwidth: 6.4 GT/s × 8 bytes = **~51.2 GB/s**

This is **NOT** 105 GB/s — that figure belongs to Orin NX (128-bit LPDDR5) or AGX Orin (256-bit LPDDR5). Do not confuse the platforms.

**Measured inference throughput ceiling** (Q3_K_M 2.07GB model, GPU 99% loaded):
- ~25 GB/s effective bandwidth utilization (~50% of theoretical peak, rest used by attention compute)

### Q3_K_M is Compute-Bound, Not Memory-Bound

During Q3_K_M inference on Orin, tegrastats shows:
- `GR3D_FREQ 99%` at ~1.0 GHz (GPU fully loaded)
- `EMC_FREQ 32%` at 3.2 GHz (memory controller only 32% utilized)
- CPU cores mostly idle (0–5% each)

This means the GPU is **compute-bound on dequantization**, not memory-bandwidth-limited. The 3-bit quantization requires complex unpacking (block reads, scale application, minimum-value restoration) that saturates GPU compute units before memory bandwidth is fully used.

**Q4_K_M can be FASTER than Q3_K_M** on Orin despite larger weights (3.4 GB vs 2.07 GB). The 4-bit format aligns with GPU-native alignment and requires much simpler dequantization, shifting the bottleneck back toward memory bandwidth. Qwen3.5-2B-Q4_K_M achieves 28.8 tok/s because the 2B has half the parameters and Q4_K_M dequantization is GPU-friendly.

## CRITICAL: Ollama's Bundled llama-server has NO CUDA (but Self-Compiled Works!)

**The llama-server binary bundled with Ollama (`/usr/local/lib/ollama/llama-server`) is compiled WITHOUT CUDA support on Jetson.** Running it directly will give CPU-only inference regardless of `-ngl` flags.

**However**, if you compile llama.cpp from source with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87`, the resulting `build/bin/llama-server` WILL find the GPU. This is verified working on Orin Nano Super (June 2026) — see `ollama-edge` skill's `references/llama-cpp-orin-build.md` for the full build + run workflow.

The self-compiled version supports `--mmproj-offload` for vision CLIP on GPU, which Ollama's Go runner blocks on Jetson iGPU. Vision inference improved from 5-10s (Ollama CPU CLIP) to 464ms (self-compiled + GPU CLIP).

```bash
# ❌ THIS RUNS ON CPU ONLY — no GPU acceleration
/usr/local/lib/ollama/llama-server -m model.gguf -ngl 24

# Symptom: logs show "warning: no usable GPU found, --gpu-layers option will be ignored"
# tegrastats shows GR3D_FREQ 0% and CPU 100%
# Inference speed drops to ~6-8 tok/s even in MAXN_SUPER mode
```

**Always use `ollama serve` (not the bundled llama-server directly) for GPU-accelerated inference on Jetson.** The Ollama daemon wraps llama-server internally with proper CUDA context and memory management:

```bash
# ✅ GPU acceleration works
OLLAMA_KV_CACHE_TYPE=q4_0 ollama serve
# Then use Ollama API on :11434
**Exception**: The direct-llama-server approach (for 128K context via `-nkvo` from the section below) will also be CPU-only on Jetson. Use it only as a last resort when context size is critical and speed is acceptable at ~6.7 tok/s.

**Self-compiled workaround**: If you need `--mmproj-offload` for vision CLIP on GPU (which Ollama blocks on Jetson iGPU), compile llama.cpp from source with CUDA and run the resulting `build/bin/llama-server` directly. This is the **current verified working setup** — Qwen3.5-2B vision with 64K context, full GPU, confirmed.

**Why this exists:** Ollama is compiled as a self-contained appliance. On Jetson, the server binary may be a generic build that doesn't link CUDA. The full Ollama daemon manages CUDA context setup and process forking internally.

**Exception**: The direct-llama-server approach (for 128K context via `-nkvo` from the section below) will also be CPU-only on Jetson. Use it only as a last resort when context size is critical and speed is acceptable at ~6.7 tok/s.

**Self-compiled workaround**: If you need `--mmproj-offload` for vision CLIP on GPU (which Ollama blocks on Jetson iGPU), compile llama.cpp from source with CUDA and run the resulting `build/bin/llama-server` directly. This is the **current verified working setup** — Qwen3.5-2B vision with 64K context, full GPU, confirmed.

Use `tegrastats` during inference — the GPU utilization signal is unambiguous:

```bash
# Run this in a separate terminal during inference:
timeout 10 tegrastats

# GPU ACTIVE (good):  GR3D_FREQ 99%  ← GPU fully loaded
# CPU offline (good):  CPU [1%@1728,0%@1728,0%@1728,...]  ← CPU mostly idle
# Power draw:          VDD_IN ~17000mW  ← GPU active power

# GPU INACTIVE (bad): GR3D_FREQ 0%   ← CPU doing all the work
# CPU pegged (bad):   CPU [99%@1728,99%@1728,...]  ← all cores maxed
# Low power (bad):    VDD_IN ~7000W  ← no GPU load
```

nvidia-smi on Jetson is unreliable — it shows "Not Supported" for memory and "No running processes found" even when CUDA is active. Trust tegrastats instead.

## How to Benchmark via Ollama API

Use the `/api/generate` endpoint with `stream=false` for clean timing data:

```bash
curl -s http://127.0.0.1:11434/api/generate \
  -d '{
    "model":"qwen35-4b-q3-64k",
    "prompt":"你的测试提示词",
    "stream":false,
    "options":{"num_predict":100,"temperature":0}
  }' | python3 -c "
import sys,json
d=json.load(sys.stdin)
ec = d.get('eval_count',0)          # generated tokens
ed = d.get('eval_duration',0)       # generation time in nanoseconds
pec = d.get('prompt_eval_count',0)  # prompt tokens processed
ped = d.get('prompt_eval_duration',0)
if ec and ed:
    speed = ec / (ed/1e9)
    print(f'生成: {speed:.1f} tok/s')
if pec and ped:
    pp_speed = pec / (ped/1e9)
    print(f'提示处理: {pp_speed:.1f} tok/s')
"
```

## Creating Custom Context Models

Create Ollama model variants with different context sizes via Modelfile:

```bash
cat > /tmp/my-model.modelfile << 'MODEL'
FROM base-model-name
PARAMETER num_ctx 65536   # 64K context
MODEL

ollama create my-model-64k -f /tmp/my-model.modelfile
```

`num_ctx` is per-model, not overridable at request time via the Ollama API.

### num_thread: Match Core Count

Ollama's default `num_thread=8` causes **oversubscription** on the 6-core Orin. Always set `num_thread=6` in Modelfile or via `OLLAMA_NUM_THREAD=6`:

```bash
PARAMETER num_thread 6   # critical — 8 threads on 6 cores hurts perf
```

### CVE-2025-33177: NvMap Security Patch Breaks cudaMalloc on L4T 36.4.7+

### Root Cause

L4T 36.4.7 shipped a security fix for **CVE-2025-33177** — an NvMap kernel driver issue where "improper tracking of memory allocations could allow a local attacker to cause memory overallocation" (CWE-400). NVIDIA staff confirmed on the [developer forum](https://forums.developer.nvidia.com/t/intermittent-nvmapmemalloc-error-12-and-cuda-allocator-crash-during-pytorch-inference-on-jetson-orin-nano/349752):

> *"The security fix adds a mechanism to prevent allocation from going into the OOM path. This led to some limitations in allocable memory."*

The patch rejects `cudaMalloc` requests once cumulative NvMap-tracked pressure approaches a safety budget — even when actual free physical memory is well above the request size. Error signature:

```
NvMapMemAllocInternalTagged: 1075072515 error 12
NvMapMemHandleAlloc: error 0
cudaMalloc failed: out of memory
```

**Impact**: Any process using `cudaMalloc` for GPU memory (llama.cpp, PyTorch) can fail with OOM on 8GB Jetson Orin despite 5+ GB free — the NvMap budget is exhausted, not physical memory.

### Known Workarounds

| Workaround | Source | Effectiveness |
|-----------|--------|--------------|
| **Downgrade to JetPack 6.2.1, don't upgrade** | [llama.cpp Discussion #16706](https://github.com/ggml-org/llama.cpp/discussions/16706) | ⭐ Most reliable — avoids the patch entirely |
| **`GGML_CUDA_VMM_BUFFERS=1`** (see below) | [PR #23732](https://github.com/ggml-org/llama.cpp/pull/23732) | ⭐ Bypasses NvMap entirely via VMM API — the proper fix |
| `sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'` | Discussion #16706 | ⚠️ Marginal — clears file cache but doesn't reset NvMap budget |
| `--no-mmap` | Discussion #16706 | ⚠️ Marginal — changes model loading path |
| Disable VPR carveout | Discussion #16706 | ⚠️ Reduces reserved GPU memory, doesn't fix NvMap |
| Reduce `-ngl` | Discussion #16706 | ❌ Workaround — just uses less GPU, not a fix |

### GGML_CUDA_VMM_BUFFERS: The Proper Fix

**PR #23732** (author: neil-the-nowledgeable) adds an opt-in allocation path for weight buffers using the CUDA Virtual Memory Management API (`cuMemCreate` / `cuMemMap`) instead of `cudaMalloc`. Enabled via:

```bash
export GGML_CUDA_VMM_BUFFERS=1
```

**Why it works**: `cuMemCreate` enters the kernel through a **different allocation path** not gated by the NvMap security patch. PyTorch already exploits this same mechanism via `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

**⚠️ Not merged into upstream**: The PR was created by an AI agent accidentally and was closed without merge. The code IS available on the PR's branch:
- PR branch: `vmm-buffers-jetson` at commit `c6bc65d2df15034e548470148dae267dd41ee525`
- Base: `ggml-org/llama.cpp` master
- Merge commit SHA: `dc2fa408e181ccb292b4ff8b4deb866233997813` (closed, not formally merged)
- File: single change to `ggml/src/ggml-cuda/ggml-cuda.cu` (~105 insertions)

To use it, you must build llama.cpp from the PR branch or cherry-pick the commit:

```bash
# Option A: Checkout PR branch
cd ~/llama.cpp
git fetch origin pull/23732/head:vmm-buffers-jetson
git checkout vmm-buffers-jetson
# Build with VMM_BUFFERS support (opt-in, on by default in that branch)
cmake -B build -DLLAMA_CUDA=ON -DGGML_CUDA_FA=ON
cmake --build build --config Release -j2 llama-server

# Option B: Apply patch manually (single file)
# The patch adds ~105 lines to ggml-cuda.cu wrapping existing VMM primitives
```

#### ⚠️ Known Limitation: VMM_BUFFERS Partial Failure

Even with `GGML_CUDA_VMM_BUFFERS=1` and a build from the PR branch, the VMM path may not fully work. Observed behavior on Jetson Orin Nano Super (JetPack R36.x):

```
VMM alloc of 348 MiB    ← VMM code path IS entered
... cuMemCreate fails with NvMap error 12 ...
... no VMM announcement message ...
```

**Diagnostic signals:**
- **Partial entry (misleading)**: Seeing `VMM alloc of N MiB` in logs does NOT mean VMM is fully functional. This log fires early in the allocation path before `cuMemCreate` is called.
- **`cuMemCreate` still blocked**: The NvMap security patch intercepts `cuMemCreate` on some kernel paths. The VMM API enters the kernel through a different code path than `cudaMalloc`, but if the NvMap accounting hasn't been reset (or if the kernel version's fix also gates `cuMemCreate`), the allocation still fails with `error 12`.
- **`device_vmm` returns false**: The ggml-cuda code checks `device_vmm` to decide whether to use the VMM path. On some Jetson L4T kernels, this capability detection returns false even when the hardware supports VMM, causing fallback to `cudaMalloc`.

**Troubleshooting steps when VMM_BUFFERS doesn't work:**
1. **Check `device_vmm` status**: Add a debug print in `ggml-cuda.cu` after `cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev)` — if false, the kernel CUDA driver doesn't advertise VMM support regardless of hardware capability.
2. **Try `cuMemGetAllocationGranularity`**: Even if VMM is advertised, the granularity query may fail if NvMap has exhausted its internal tracking resources.
3. **Full reboot**: NvMap budget resets on system boot. One successful VMM allocation may work after reboot before cumulative allocations exhaust the budget again.
4. **Fallback**: If `GGML_CUDA_VMM_BUFFERS=1` fails, revert to `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` which uses `cudaMallocManaged` — this bypasses NvMap entirely for tensor data (though compute buffers still use `cudaMalloc` and remain carveout-limited).

**Related resources:**
- [PR #23732 on GitHub](https://github.com/ggml-org/llama.cpp/pull/23732) — code + discussion
- [PyTorch Issue #185240](https://github.com/pytorch/pytorch/issues/185240) — identical crash on Jetson Orin Nano Super
- [llama.cpp Discussion #16706](https://github.com/ggml-org/llama.cpp/discussions/16706) — community thread, 40+ comments
- [NVIDIA Forum #349752](https://forums.developer.nvidia.com/t/intermittent-nvmapmemalloc-error-12-and-cuda-allocator-crash-during-pytorch-inference-on-jetson-orin-nano/349752) — official NVIDIA confirmation

### CUDA Heap Fragmentation vs NvMap Issue

**Important distinction**: There are TWO separate issues that both produce `cudaMalloc failed: out of memory`:

1. **NvMap budget exhausted** (CVE-2025-33177) — cumulative allocation tracking refuses new `cudaMalloc`. Happens even with 6+ GB free. Fixed by VMM_BUFFERS or downgrade JetPack.

2. **CUDA heap fragmentation** — during model loading, llama.cpp allocates many per-layer intermediate buffers (~8 MB each for 24+ layers). These fragment the CUDA heap. When the KV cache later needs a large contiguous block (e.g., 1872 MB for Ministral 3B at 64K), the heap cannot find a single big enough free region, even though total free memory is sufficient.

**How to tell them apart:**
- **NvMap issue**: `cudaMemGetInfo` shows 6+ GB free, but the FIRST `cudaMalloc` call for model weights fails. Rebooting helps temporarily until cumulative allocations exhaust the budget again.
- **Fragmentation issue**: Model loads partially (small allocations succeed), then the large KV cache allocation fails. `cudaMemGetInfo` shows free memory dropping then recovering as intermediate buffers are freed.

This Jetson Orin Nano Super (JetPack R36.x) has both issues.

## Context Limit Testing & CUDA Fragmentation

When determining a model's maximum stable context on Jetson Orin with UMA + unified memory, the limiting factor is often **CUDA heap fragmentation** rather than total memory.

#### Binary Search for Max Context

```bash
for ctx in 32768 36000 38000 40000; do
  printf "FROM working-base-model\\nPARAMETER num_ctx %d\\n" $ctx > /tmp/MF-$ctx
  ollama create test-$ctx -f /tmp/MF-$ctx 2>/dev/null
  output=$(timeout 30 bash -c "echo 'hi' | GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 ollama run test-$ctx 2>&1")
  if echo "$output" | grep -q "out of memory"; then echo "$ctx: ❌"; else echo "$ctx: ✅"; fi
  ollama rm test-$ctx 2>/dev/null
done
```

**⚠️ Use `-f /path/to/file`, NOT `-f -` (stdin).** Ollama 0.30.0 `ollama create -f -` silently fails — model is created without the custom `num_ctx`, falling back to the base model's default. This caused a false "64K works" claim when the model was actually running at 32K.

#### CUDA Memory Monitoring During Model Load

```python
import ctypes, subprocess
cuda = ctypes.CDLL("libcudart.so"); cuda.cudaSetDevice(0)
free = ctypes.c_size_t(); total = ctypes.c_size_t()

cuda.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
print(f"Before: {free.value/1024/1024:.0f} MB free")
# ... run ollama in subprocess while polling cudaMemGetInfo
cuda.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
print(f"After:  {free.value/1024/1024:.0f} MB free")
```

Typical 64K OOM trace (Ministral 3B Q4_K_M):
```
5653→5643→5569→5446→5427→5424 MB  ← model weights loaded (~8 MB cudaMalloc)
5424→4473→3369→2771→3365 MB        ← per-layer buffers allocated, KV cache FAILS
```
The drop from 5424→2771 = 2653 MB, then recovery by 594 MB. KV cache needs 1872 MB contiguous — heap is too fragmented.

#### Root Cause

`cudaMalloc` can allocate 1872 MB from a **clean** heap (tested: ✅). But during model loading, llama.cpp allocates many per-layer intermediate buffers that fragment the CUDA heap. By the time the KV cache needs its contiguous 1872 MB block, no single block is large enough.

**Architecture matters** — more layers or larger per-layer buffers = more fragments:

| Model | Arch | Layers | KV Cache @64K | Max Ctx | 
|-------|------|--------|---------------|---------|
| **Ministral 3B** | Mistral3 | 24 | 1872 MB | **~39K** |
| **Qwen3.5-4B** | Qwen35 (SSM) | 32 | ~smaller | **~64K** ✅ |
| **Qwen3.5-2B** | Qwen35 | 24 | ~smaller | **80K+** ✅ |

#### Defrag Trick (Limited)

Pre-allocate 2030 MB via cudaMalloc, then free → heap consolidates. The 1872 MB KV cache then succeeds. **But this only works in the same CUDA context** — Python's ctypes creates a separate context from Ollama's Go+CGo process, so defragging from outside doesn't help Ollama's internal allocations.

#### Env Vars Tested (None Fix Fragmentation)

| Env Var | Result |
|---------|--------|
| `CUDA_MALLOC_USE_HOST_MEMORY=1` | ❌ Unsupported on L4T R36.x/CUDA 12.6 |
| `CUDA_DEVICE_MEMORY_LIMIT=0` | ❌ OOM |
| `CUDA_MALLOC_USE_NVMEM=1` | ❌ No effect |
| `OLLAMA_NO_KV_OFFLOAD=1` | ❌ Not supported in Ollama 0.30.0 |

#### Practical Limit

**Ministral 3B Q4_K_M on Jetson Orin Nano Super 8GB:**
- **~39K context ✅** at ~20 tok/s
- **40K+ context ❌** — fragmentation ceiling

To exceed this: upgrade Ollama (better allocation order), use Qwen3.5 (smaller per-layer footprint), or run llama-server directly with `--no-kv-offload`.

### OLLAMA_NUM_BATCH Pitfall

The `OLLAMA_NUM_BATCH` environment variable (if set globally in systemd override.conf) **overrides** the Modelfile's `num_batch`. If you set `num_batch 512` in a Modelfile but `OLLAMA_NUM_BATCH=2048` is in the env, the model loads with batch=2048 and may OOM on compute buffers. Either remove the env var from systemd, or ensure Modelfile values are lower than the env default.

## Inference: Use ollama, Not llama-server Directly

Ollama's bundled llama.cpp build supports Qwen3.5 VL GGUFs and SSM architectures that direct llama-server cannot load. It also supports native KV cache quantization. But the **most important reason** is that the bundled `llama-server` binary has NO CUDA support (see section above).

```bash
# Pull model
ollama pull qwen3.5:4b

# Create optimized config with partial GPU offload + KV cache quantization
export OLLAMA_KV_CACHE_TYPE=q4_0
ollama create qwen3.5:4b-fast -f - << 'MODELFILE'
FROM qwen3.5:4b
PARAMETER num_gpu 20
PARAMETER num_ctx 8192
PARAMETER num_thread 6
PARAMETER num_batch 64
MODELFILE

# Run (KV cache quantization applies via env var)
OLLAMA_KV_CACHE_TYPE=q4_0 ollama run qwen3.5:4b-fast
```

Performance on 4GB carveout with q4_0 KV cache (`OLLAMA_KV_CACHE_TYPE=q4_0`):

| Config | GPU Layers | Context | Speed | Notes |
|--------|-----------|---------|-------|-------|
| qwen35-4b-q3 (Q3_K_M, 2.07GB), full GPU, q4_0 KV | 24/24 | 65536 | **12.3 tok/s** ✅ | Sweet spot — 80K also works at same speed, choose based on context need |
| qwen35-4b-q3 (Q3_K_M), full GPU, q4_0 KV, batch=256, FA on | 24/24 | 32768 | **12.17 tok/s** | Baseline with flash-attention |
| qwen35-4b-q3 (Q3_K_M), full GPU, q4_0 KV, batch=256, FA off | 24/24 | 32768 | **11.86 tok/s** | Flash attention only ~2.6% benefit on Jetson |
| qwen35-4b-q3 (Q3_K_M), full GPU, q4_0 KV, batch=512, FA on | 24/24 | 65536 | **12.32 tok/s** | batch=512 vs 256 makes negligible decode difference |
| qwen3.5:2b-q4 (Q4_K_M, 1.9GB), full GPU, no thinking | 24/24 | 65536 | **28.84 tok/s** ⭐ | 2B model — way faster than 4B for text-only tasks |
| qwen3.5:2b-q4 (Q4_K_M, 1.9GB), full GPU, no thinking, prefill | 24/24 | — | **150.5 tok/s** | Prefill (prompt processing) speed |
| qwen3.5:4b (Q4_K_M, 3.4GB), full GPU, q4_0 KV | 24/24 | 16384 | **22.87 tok/s** ⭐ | Best balance with Q4 |
| qwen3.5:4b (Q4_K_M), full GPU, q4_0 KV | 24/24 | 4096 | ~14 tok/s | Smaller ctx, same GPU |
| qwen3.5:4b (Q3_K_M, 2.07GB), full GPU, q4_0 KV | 24/24 | 131072 | OOM ❌ | 2.07GB model + ~2.15GB KV cache + ~0.5GB compute buffers > 4GB carveout |
| qwen3.5:4b (Q3_K_M, 2.07GB), CPU only via bundled llama-server | 0/24 | 131072 | 6.7 tok/s ❌ | Last resort — no GPU acceleration. User judged "too slow" |
| qwen35-4b-q3 (Q3_K_M), Ollama MAXN_SUPER | 24/24 | 65536 | 12.3 tok/s | **GPU 99%** — hardware ceiling reached |
| qwen35-4b-q3 (Q3_K_M), Ollama MAXN_SUPER | 24/24 | 81920 | **12.4 tok/s** ✅ | Full GPU — same speed as 64K. Model-weight bandwidth dominates, not KV cache |
| qwen3.5:4b, 16 GPU, q4_0 KV | 16/24 | 8192 | ~7.6 tok/s | Old baseline |
| qwen3.5:4b, 12 GPU, q4_0 KV | 12/24 | 16384 | ~5 tok/s | CPU bottleneck |
| qwen3.5:2b, full GPU, q4_0 KV | 24/24 | 32768+ | ~15+ tok/s | Larger ctx possible |
| qwen3.5:2b, full GPU, q4_0 KV | 24/24 | 65536 | ~15 tok/s | Max ctx verified |

Key finding: With q4_0 KV cache, **16K context + full 24 GPU layers is simultaneously achievable** on qwen3.5:4b. The bottleneck at 24K+ is compute graph buffers (~300-600MB via `ggml_gallocr`), not KV cache memory.

### 128K Context Breakthrough: Bypass Ollama with Direct llama-Server

For context beyond 16K (up to 128K), Ollama's API cannot handle the memory split correctly. **Solution:** run Ollama's own bundled llama-server binary directly with `-nkvo` (no-kv-offload).

**Key insight:** On a 4GB GPU carveout with 8GB total RAM, model weights (3.2GB) + KV cache + compute buffers together don't fit. But by splitting:
- **Model weights → CPU** (system RAM)
- **KV cache → GPU** (CUDA carveout)
- KV cache at q4_0 for 128K is only ~288MB → fits easily in 4GB

**Command:**
```bash
# Find the Ollama-model blob path first
ollama show qwen3.5:4b --modelfile 2>/dev/null | grep FROM
# e.g., sha256-81fb60c7daa80fc1123380b98970b320ae233409f0f71a72ed7b9b0d62f40490
# Blob lives at ~/.ollama/models/blobs/<sha256>

# Run directly, bypassing Ollama:
/usr/local/lib/ollama/llama-server \
  --model ~/.ollama/models/blobs/sha256-<...> \
  --mmproj ~/.ollama/models/blobs/sha256-<...> \
  -c 131072 \                       # 128K context
  -ngl 0 \                          # model weights → CPU
  -nkvo \                           # no-kv-offload: keep KV cache on GPU
  --cache-type-k q4_0 \             # quantized KV cache
  --cache-type-v q4_0 \
  --flash-attn auto \
  -t 6 \                            # 6 CPU threads
  --port 8082 \
  --host 127.0.0.1 \
  --no-webui \
  --chat-template chatml
```

**Performance:**
| Metric | Value |
|--------|-------|
| Prompt processing (128K fill) | 18.6 tok/s |
| Text generation | 6.7 tok/s |
| CUDA memory for KV cache | ~288 MB |
| System RAM for model weights | ~3.2 GB |
| System RAM total in use | ~6.3 GB (out of 7.4) |

**Why this works:** The GGUF model is a VL (vision-language) variant. Ollama's bundled llama-server detects this and performs compat transformations (concat QKV tensors, fp16→fp32 promotion, etc.) during loading — transformations that other llama-server builds lack. Loading takes ~10-15 seconds due to these transforms.

**Caveat:** The `--mmproj` flag must point to the SAME blob as `--model` for Ollama VL GGUFs (Ollama stores them as self-referencing single blobs containing both text and vision tensors). This is specific to Ollama's blob storage format. Only works with Ollama's bundled llama-server, not a separately compiled build.

**Environment variable equivalent:** `LLAMA_ARG_KV_OFFLOAD=0` achieves the same as `-nkvo`.

Note: The `OLLAMA_KV_CACHE_TYPE` env var is per-process. Set it in your shell before `ollama serve` or pass it with each `ollama run` command. It does NOT persist in Modelfiles.

**Qwen3.5 thinking mode**: Qwen3.5 models have thinking mode enabled by default. During CLI inference, the model silently generates a long thinking chain before responding, which can cause `ollama run` to appear stuck or timeout. Add `--think=false` to disable:

```bash
OLLAMA_KV_CACHE_TYPE=q4_0 ollama run qwen3.5:4b-opt --think=false "hello"
```

For Hermes API calls, the thinking mode is handled server-side; only CLI `ollama run` needs this flag.

## TurboQuant Branch

[TurboQuant](https://github.com/TheTom/llama-cpp-turboquant) has `turbo4`/`turbo3`/`turbo2` KV cache compression types — may free memory for more GPU layers. Supports flags: `--cache-type-k turbo4 --cache-type-v turbo4`.

### Build on Jetson Orin

```bash
git clone https://github.com/TheTom/llama-cpp-turboquant.git
cd llama-cpp-turboquant && mkdir build && cd build
# Use same CMakeCache.txt workaround as above
cmake .. -DLLAMA_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF
make -j2 llama-server  # use -j2, never -j4+ (OOM on 8GB)
```

### Slow Compile Workaround: Fix Missing .cu.o Files

On Jetson, `make -j2` can produce a **race condition** where a `.cu.o` file is missing when `ar` tries to build `libggml-cuda.a`. Error:
```
/usr/bin/ar: CMakeFiles/ggml-cuda.dir/template-instances/fattn-vec-instance-....cu.o: 没有那个文件或目录
```

**Fix**: compile the missing file manually using the same flags as the build, then re-run `make` (which detects the .o already exists and only needs to relink):

```bash
# Find the source file
find .. -name "fattn-vec-instance-turbo3_0-turbo3_0.cu" -type f

# Get build flags from flags.make
cat build/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/flags.make
# Use the CUDA_DEFINES, CUDA_INCLUDES, and CUDA_FLAGS from that file

# Compile manually
/usr/local/cuda-12.6/bin/nvcc -c \
  -o build/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/template-instances/fattn-vec-instance-turbo3_0-turbo3_0.cu.o \
  ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo3_0-turbo3_0.cu \
  -D<CUDA_DEFINES_flags> \
  -I<include_paths> -isystem=/usr/local/cuda/include \
  <CUDA_FLAGS> -std=c++17

# Then re-run make (incremental — only re-links):
make -j2 llama-server
```

### Running with TurboQuant

```bash
./build/bin/llama-server -m model.gguf -ngl 26 \
  --cache-type-k turbo4 --cache-type-v turbo4 -c 8192 --port 8123
```

### Qwen3.5 GGUF Architecture Specifics (from actual GGUF dump)

Current Qwen3.5 4B GGUF files store the following architecture metadata. This is the actual data extracted from a real `qwen3.5-4b-Q4_K_M.gguf` (3.2 GB):

| Key | Value |
|-----|-------|
| `general.architecture` | `qwen35` |
| `qwen35.block_count` | 32 |
| `qwen35.embedding_length` | 2560 |
| `qwen35.attention.head_count` | 16 |
| `qwen35.attention.key_length` | 256 |
| `qwen35.attention.value_length` | 256 |
| `qwen35.feed_forward_length` | 9216 |
| `qwen35.context_length` | 262144 |
| `qwen35.full_attention_interval` | 4 |
| `qwen35.rope.dimension_count` | 64 |
| `qwen35.rope.dimension_sections` | `[11, 11, 10]` — **3 values** |
| `qwen35.rope.freq_base` | 10000000.0 |
| `qwen35.rope.mrope_interleaved` | True |
| `qwen35.ssm.conv_kernel` | 4 |
| `qwen35.ssm.group_count` | 16 |
| `qwen35.ssm.inner_size` | 4096 |
| `qwen35.ssm.state_size` | 128 |
| `qwen35.ssm.time_step_rank` | 32 |

**Critical: `head_count_kv` is a per-layer array**, not a single value:
```
qwen35.attention.head_count_kv: [0,0,0,4, 0,0,0,4, 0,0,0,4, 0,0,0,4,
                                   0,0,0,4, 0,0,0,4, 0,0,0,4, 0,0,0,4]
```
- `0` = full attention layer (every 4th layer, per `full_attention_interval=4`)
- `4` = recurrent/linear attention layer (gated delta net)

### Qwen3.5 GGUF Compatibility: Mainline vs TurboQuant vs Ollama (June 2026)

The critical difference between the two llama.cpp builds on this machine:

| Aspect | Mainline (`~/llama.cpp`) | TurboQuant (`~/llama-cpp-turboquant`) | Ollama |
|--------|-------------------------|---------------------------------------|--------|
| `qwen35.cpp` rope_sections | **3** (correct) | **4** (wrong — needs fix) | Bundled (correct) |
| `qwen35.cpp` LLAMA_LOAD_LOCALS | **Not affected** | **Bug** — uses layer-0 n_embd_k_gqa for all full-attn layers | Bundled (fixed) |
| `done_getting_tensors` | Strict (crashes on VL GGUFs) | Same — needs `partial=true` for VL | Handles VL GGUFs |
| Qwen3.5 graph code | Up-to-date | Fork missing upstream additions | Bundled (full) |
| **Can load Qwen3.5 4B?** | Should work* | **No** — hits graph assertion after fixing 3 issues | **Yes** ✅ |
| **Can load Qwen3.5 VL GGUF (400+ vision tensors)?** | **No** ❌ | **No** ❌ | **Yes** ✅ |

**Qwen3.5 VL GGUF** (the one with 400+ vision tensors in the GGUF file, like `blk.0.attn_k.weight` shaped `[2560,1024,1,1]` instead of `[2560,0]`) is a vision-language model variant. Direct llama-server builds fail at the graph construction stage even after fixing the rope sections and partial load issues. Only Ollama ships a fully patched build that handles both the text-only and VL variants. **If you have a VL GGUF, always use Ollama — do not attempt to patch llama.cpp.**

\* Mainline hasn't been tested in this session; it may work if built with CUDA.

### Inspecting GGUF Tensor Names on Slow Filesystems

On Jetson with SD card storage, reading 3.2GB GGUF files via Python (`open()`, `mmap`, or even `head -c 100K`) consistently times out. Use `xxd` for minimal header reads:

```bash
# Read GGUF header only (fast, even on SD card)
xxd -l 256 model.gguf | head -5
# Parse: magic(4) + version(4) + tensor_count(8) + kv_count(8)
```

For tensor name extraction (may still timeout), use dd + grep with null separator:
```bash
dd if=model.gguf bs=1024 count=200 2>/dev/null | tr '\\0' '\\n' | grep "blk\." | head -5
```
This may still timeout on SD card — expect I/O bottlenecks on Jetson.

### Incremental Rebuild (Fast)

After making source changes, incremental build is much faster than full build:
```bash
cd build && make -j2 llama-server
# Only recompiles changed .cpp/.cu files, then relinks
```

## NVIDIA Official Docker Image

A pre-built llama.cpp Docker image exists for Jetson Orin:

```
ghcr.io/nvidia-ai-iot/llama_cpp:latest-jetson-orin
```

**Caveats:**
- Image is **>5GB** — may take 10+ minutes to pull on typical broadband
- No `nvidia-container-runtime` installed on stock Jetson — `--runtime=nvidia` won't work
- Binary can be extracted to host, but may have **library compatibility issues** (the binary statically embeds cpp-httplib which opens OpenSSL symbols not present on host)
- The image contains **upstream llama.cpp, NOT TurboQuant** — no `turbo4` KV cache types

**Extract binary to host** (use `docker exec cat`, not `docker cp` which is slow):
```bash
docker create --name tmp_llama ghcr.io/nvidia-ai-iot/llama_cpp:latest-jetson-orin
docker run --rm -d --name tmp_llama_daemon ghcr.io/nvidia-ai-iot/llama_cpp:latest-jetson-orin sleep 9999
docker exec tmp_llama_daemon cat /opt/llama.cpp/build/bin/llama-server > /home/orin/llama-server-docker
docker kill tmp_llama_daemon
```

Binary paths inside container: `/opt/llama.cpp/build/bin/llama-server`, `/opt/llama.cpp/install/bin/llama-server`, `/usr/local/bin/llama-server`

## Architecture Support: Qwen3.5 Requires Newer llama.cpp

Qwen3.5 uses an **SSM-based architecture** (state space model) not supported by llama.cpp pre-v2025. Symptoms:
- "unknown architecture: 26" error when loading
- Fix: use the latest llama.cpp (either self-built via the workaround above, or via ollama)

ollama's bundled llama.cpp is newer and supports Qwen3.5 out of the box. The local `/home/orin/llama.cpp` build (pre-2025) does not — you must clone TurboQuant or the latest upstream.

## Ollama Model Lifecycle Management

Over weeks of experimentation, Ollama accumulates many model variants that share underlying GGUF blobs. Cleaning efficiently requires understanding blob deduplication.

### Blob Sharing Model

Ollama deduplicates by SHA256 digest. Multiple model tags referencing the **same GGUF file** share a single blob on disk — deleting individual tags does **NOT** free space:

```bash
# ❌ These only remove tags, NOT blobs (if another tag shares the blob):
ollama rm qwen3.5:2b-gpu qwen3.5:2b-notthink qwen3.5:2b-q4-64k
# All 4 share the same 1855MB blob referenced by 2b-q4_K_M
```

Only when the **last tag** referencing a blob is deleted does Ollama delete the blob file.

### How to Identify Shared Blobs

```bash
# Method 1: Group models by identical blobs (most useful)
python3 << 'EOF'
import json, os
manifest_dir = os.path.expanduser("~/.ollama/models/manifests/registry.ollama.ai/library")
blob_groups = {}

for model in sorted(os.listdir(manifest_dir)):
    mp = os.path.join(manifest_dir, model)
    if not os.path.isdir(mp): continue
    for tag in os.listdir(mp):
        with open(os.path.join(mp, tag)) as f:
            data = json.load(f)
        sig = tuple(sorted(l["digest"] for l in data.get("layers", [])))
        blob_groups.setdefault(sig, []).append(f"{model}:{tag}")

for sig, models in blob_groups.items():
    if len(models) > 1:
        print(f"{len(models)} models share same blob:")
        for m in models:
            print(f"  • {m}")
        print()
EOF

# Method 2: Find which blobs are shared across models
python3 << 'EOF'
import json, os
manifest_dir = os.path.expanduser("~/.ollama/models/manifests/registry.ollama.ai/library")
from collections import defaultdict
blob_refs = defaultdict(set)

for model in sorted(os.listdir(manifest_dir)):
    mp = os.path.join(manifest_dir, model)
    if not os.path.isdir(mp): continue
    for tag in os.listdir(mp):
        with open(os.path.join(mp, tag)) as f:
            data = json.load(f)
        for layer in data.get("layers", []):
            blob_refs[layer["digest"]].add(f"{model}:{tag}")

for digest, refs in sorted(blob_refs.items(), key=lambda x: -len(x[1])):
    if len(refs) > 1:
        mb = sum(l["size"] for l in json.load(open(os.path.join(
            manifest_dir, list(refs)[0].split(":")[0],
            list(refs)[0].split(":")[1] if ":" in list(refs)[0] else "latest"
        ))).get("layers", []) if l["digest"] == digest) // 1024 // 1024
        print(f"[{mb}MB] shared by {len(refs)} models:")
        for r in sorted(refs):
            print(f"  • {r}")
EOF
```

### When Tags Are the Right Tool

Tags are good for creating model **aliases with different runtime parameters** (context size, batch size, GPU layers) all pointing at the same GGUF. This costs zero disk space:

```bash
# All these cost 0 extra disk — same GGUF, different params:
ollama create my-model-64k -f <(echo -e "FROM base\\nPARAMETER num_ctx 65536")
ollama create my-model-32k -f <(echo -e "FROM base\\nPARAMETER num_ctx 32768")
```

### Batch Cleanup Pattern

When cleaning experimentation cruft (28 models → 2 as done in one session):

```bash
# Step 1: Delete all variant tags (blobs stay if any tag still references them)
ollama rm $(ollama list | grep 'qwen3.5:4b' | awk '{print $1}')

# Step 2: Delete standalone models (their blob IS freed)
ollama rm gemma4:e2b qwen3:4b llama3.2:3b

# Step 3: Verify disk freed
du -sh ~/.ollama/models/blobs/
```

### Source GGUF Files vs Ollama Blobs

The original downloaded `.gguf` files (e.g., in `~/models/`) are **independent** from Ollama's blobs. Ollama imports them into content-addressed blobs. Deleting the source file saves disk but the Ollama model still works:

```bash
# Source files are safe to delete after import IF:
# 1. The Ollama model loads successfully (ollama run works)
# 2. You don't need to re-import (e.g., for a different quantization)
```

Check if a source GGUF matches an Ollama blob (they often differ — different quantization or download):

```bash
sha256sum ~/models/my-model.gguf
# Compare hash prefixes against ollama manifest digests
cat ~/.ollama/models/manifests/registry.ollama.ai/library/mymodel/latest |
  python3 -c "import json,sys; [print(l['digest']) for l in json.load(sys.stdin)['layers']]"
```

### CMA State After Cleanup

CMA (256MB pool) remains fragmented even after deleting all models and dropping caches. This is because the nvgpu kernel driver pins CMA pages for internal GPU engine allocations. CMA fragmentation does **NOT** affect model loading (models use CUDA carveout + unified memory, not CMA).

## Time Expectations

On Jetson Orin arm64, a full CUDA build of llama.cpp takes **well over 10 minutes** — the 600s timeout in Hermes terminal is insufficient. Use background mode with a generous timeout:

```python
terminal("cd build && make -j2 llama-server", background=True,
         notify_on_complete=True, timeout=1800)
```

For reference: compiling all CUDA `.cu.o` files takes ~8 minutes, then the link phase another 2-3 minutes. The remaining time is CPU backend + common libs + UI (npm/vite build adds ~5 minutes).

### Pitfalls

- **Don't** run `cmake -DLLAMA_CUDA=ON` fresh — it hangs for minutes or times out. Always pre-populate CMakeCache.txt.
- **Don't** use `make -j4`+ for CUDA builds — nvcc gets killed under memory pressure on 8GB. Max `-j2`.
- **Don't** expect full GPU offload on 4GB carveout — leave room for compute buffers (model ~3.4GB + buffers ~0.6GB = OOM). Use partial offload (`num_gpu 16-20`) or q4_0 KV cache.
- **Don't** rely on `make` to complete within 600s — use background mode with timeout=1800.
- **Library mismatch** for Docker-extracted binaries: the cpp-httplib used by llama-server may have OpenSSL version dependencies that don't match the host. Prefer running from the same container.
- **ollama vs local llama-server** — if you need Qwen3.5/SSM support, ollama already has it. Only build from source if you need a specific fork feature (e.g., TurboQuant's `turbo4` compression).
- **Qwen3.5 VL GGUF cannot be loaded by any direct llama-server build** (mainline or TurboQuant). The VL GGUF contains 400+ vision tensors that the text-only handler doesn't recognize. Only Ollama's patched build supports it. If you get `GGML_ASSERT(ggml_nelements(a) == ne0*ne1*ne2)` after fixing rope sections and partial load, the VL graph builder is missing from the fork.
- **No `no-kv-offload` in Ollama API** — Ollama 0.30.0 Modelfile does NOT support `no-kv-offload` or `kv_offload` parameters. However, **Ollama's bundled llama-server binary** (`/usr/local/lib/ollama/llama-server`) **does** support `-nkvo` natively. Run llama-server directly (bypassing Ollama) to split model weights (CPU) and KV cache (GPU) for context beyond 16K. Use `OLLAMA_KV_CACHE_TYPE=q4_0` for Ollama-based setups to shrink KV cache memory on GPU rather than moving it to CPU.
- **Model + KV cache + compute buffers must fit in 4GB** — even with q4_0 KV cache, 24-layer GPU may OOM on qwen3.5:4b at 16K context. The compute graph buffers (`ggml_gallocr`) add ~300-600MB overhead.

## VLM (Vision Language Model) Deployment on Jetson Orin 8GB

Running vision models on 8GB unified memory with 4GB GPU carveout requires careful model selection. The GPU carveout (4GB hardware limit, ~3.5GB usable after CUDA overhead) can fit small vision models like MiniCPM-V-4.6 fully or larger models partially.

### Recommended Small VL GGUF Models (效果/内存比排序)

| Rank | Model | Size | Arch | Runtime Mem | Notes |
|------|-------|------|------|-------------|-------|
| 🥇 | **Qwen3-VL-2B-Instruct** (Q3_K_M) | ~1.6GB (896MB + 781MB mmproj) | QWEN3VL | ~2.2GB | **Best balance**. 806K downloads, TurboQuant compatible, latest Qwen3 VL arch |
| 🥈 | **MiniCPM-V-4.6** (Q4_K_M) | **505MB single file!** | MINICPMV4_6 (merged GGUF) | ~0.8GB | **Easiest to run**. No mmproj needed. 1.3B params, 40K downloads |
| 🥉 | **SmolVLM2-2.2B-Instruct** (Q4_K_M) | ~1.6GB (1.06GB + 565MB mmproj) | IDEFICS3 | ~2.2GB | HF official, 14K downloads, solid middle ground |
| #4 | **Qwen2.5-VL-3B-Instruct** (IQ3_XXS) | ~2.5GB (1.24GB + 1.28GB mmproj) | QWEN25VL | ~3.2GB | Better quality but higher memory |
| #5 | **InternVL2_5-4B** (Q4_K_M) | ~2.3GB (2.0GB + 325MB mmproj) | INTERNVL | ~3.0GB | Best understanding, compact mmproj |

### Architecture Support in TurboQuant

All these architectures are supported by TurboQuant's `tools/mtmd/clip.cpp`:
- **QWEN2VL** — Qwen2.5-VL-3B
- **QWEN3VL** — Qwen3-VL-2B/4B
- **QWEN35** — Qwen3.5 text backbone (used by MiniCPM-V-4.6)
- **IDEFICS3** — SmolVLM2
- **INTERNVL** — InternVL2_5
- **MINICPMV4_6** — MiniCPM-V-4.6 (dedicated graph builder in clip.cpp)

### Download Commands (via hf-mirror.com)

HuggingFace is blocked in China. Use hf-mirror.com with `wget`:

```bash
cd /home/orin

# Plan A: Qwen3-VL-2B (recommended primary)
wget -O qwen3vl-2b-q3k_m.gguf "https://hf-mirror.com/unsloth/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3-VL-2B-Instruct-Q3_K_M.gguf"
wget -O mmproj-qwen3vl.gguf "https://hf-mirror.com/unsloth/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-F16.gguf"

# Plan B: MiniCPM-V-4.6 (emergency backup, single file)
wget -O minicpmv-4.6-q4km.gguf "https://hf-mirror.com/openbmb/MiniCPM-V-4.6-gguf/resolve/main/MiniCPM-V-4_6-Q4_K_M.gguf"

# Plan C: SmolVLM2-2.2B (middle option)
wget -O smolvlm2-2.2b-q4km.gguf "https://hf-mirror.com/ggml-org/SmolVLM2-2.2B-Instruct-GGUF/resolve/main/SmolVLM2-2.2B-Instruct-Q4_K_M.gguf"
wget -O mmproj-smolvlm2.gguf "https://hf-mirror.com/ggml-org/SmolVLM2-2.2B-Instruct-GGUF/resolve/main/mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf"
```

**Tip**: wget downloads may stall on 3GB+ files from hf-mirror.com. For files <2GB, direct wget usually works. For larger files, use `wget -c` (continue) or split into segments.

### Qwen3.5-2B Vision on Self-Compiled llama-server (Verified Working, 64K)

This is the **actually-tested** vision setup on Jetson Orin 8GB with 4GB carveout. Unlike the recommended models above (which were researched but not all deployed), this workflow was verified end-to-end.

**Key constraint**: The user insists on GPU-only inference — CPU inference is not acceptable even for vision.

🚀 **突破**: Self-compiled `~/llama.cpp/build/bin/llama-server` (CUDA on sm_87) now runs Qwen3.5-2B vision with 64K context, full GPU, OpenAI `image_url` format.

#### Model Files

| File | Size | Source |
|------|------|--------|
| `qwen3.5-2b-q4k_m.gguf` | 1.9 GB | `unsloth/Qwen3.5-2B-GGUF` (via hf-mirror.com) |
| `mmproj-Qwen3.5-2B-F16.gguf` | 637 MB | Same repo |

#### Launch Command (Verified Config, 64K vision, 28 tok/s on GPU)

```bash
# CRITICAL: Run jetson_clocks first — GPU can idle at 306MHz (1/3 of max 1020MHz)
sudo jetson_clocks

cd ~/llama.cpp/build/bin
./llama-server \
  -m ~/models/qwen3.5-2b-vision-64k.Q4_K_M.gguf \
  --mmproj ~/models/mmproj-Qwen3.5-2B-F16.gguf \
  -c 65536 \
  --host 127.0.0.1 --port 18082 \
  -ngl 20
```

**Key findings:**
- `--no-mmap` causes CMA allocation failures (NvMap error 12) — **omit it**
- `--cache-type-k/v q4_0` adds overhead → ~24 tok/s instead of 28 tok/s — **omit them**
- Running `sudo jetson_clocks` is **critical** — without it GPU idles at 306 MHz (1/3 of 1020 MHz max), dropping speed from 28 to ~24 tok/s
- The vision model (2.0GB + mmproj 885MB) + F16 KV cache at 64K fits on 8GB Orin with proper CMA cleanup

#### systemd Service (Auto-start + jetson_clocks)

```ini
[Unit]
Description=Hermes Qwen-Vision 2B 64K (fallback + vision)
After=network.target

[Service]
Type=simple
User=orin
ExecStartPre=/usr/bin/jetson_clocks
ExecStart=/home/orin/llama.cpp/build/bin/llama-server \
  -m /home/orin/models/qwen3.5-2b-vision-64k.Q4_K_M.gguf \
  --mmproj /home/orin/models/mmproj-Qwen3.5-2B-F16.gguf \
  --host 127.0.0.1 --port 18082 \
  -ngl 20 \
  --ctx-size 65536
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

The `ExecStartPre=/usr/bin/jetson_clocks` ensures GPU is locked at 1020 MHz before llama-server starts, avoiding the idle-frequency trap.

#### Speed Verification

```bash
# Expected output: 100 tok / 3.6s = 28 tok/s
timeout 60 curl -s -X POST http://127.0.0.1:18082/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"/home/orin/models/qwen3.5-2b-vision-64k.Q4_K_M.gguf","messages":[{"role":"user","content":"1+1=?"}],"max_tokens":100,"stream":false}' | python3 -c "
import sys,json; d = json.load(sys.stdin); t = d.get('timings',{})
gt,gn = t.get('predicted_ms',0)/1000, t.get('predicted_n',1)
print(f'生成: {gn} tok / {gt:.2f}s = {gn/gt:.0f} tok/s')
"
```

#### Hermes Config

```yaml
auxiliary:
  vision:
    provider: qwen-vision
    model: /home/orin/models/qwen3.5-2b-vision-64k.Q4_K_M.gguf
    base_url: http://127.0.0.1:18082/v1
    api_key: not-needed
    timeout: 300
    extra_body:
      num_ctx: 65536
fallback_model:
  provider: qwen-vision
  model: /home/orin/models/qwen3.5-2b-vision-64k.Q4_K_M.gguf
  base_url: http://127.0.0.1:18082/v1
  api_key: not-needed
```

### Performance Expectations (Current Working Setup)

On Jetson Orin 8GB with 4GB carveout, self-compiled CUDA llama-server, Qwen3.5-2B vision:

- **Qwen3.5-2B vision, GPU full, 64K ctx**: ~28 tok/s generation, ~37 tok/s image processing
- **Qwen3.5-4B (Q3_K_M), full GPU, q4_0 KV**: ~12 tok/s (text only, no vision tested)
- **Ministral 3B**: ~16-18 tok/s (text only)
- **Qwen3.5-2B (Q4_K_M), full GPU**: 28-30 tok/s text, ~28 tok/s vision gen

### Known Issues (Jetson Orin Vision)

- **Ollama's bundled `/usr/local/lib/ollama/llama-server` has NO CUDA on Jetson** — direct use gives CPU-only inference. Always use `ollama serve` for Ollama-based GPU inference, or self-compiled `~/llama.cpp/build/bin/llama-server` for direct server mode.
- **Compute buffers use `cudaMalloc` (not Unified Memory)** — the `ggml_gallocr` scratch space is strictly limited to the 4GB carveout, even with `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`. This caps `num_batch` at ~256-512.
- **First vision inference is slower** — subsequent requests benefit from warm mmproj cache.
- **Qwen3.5-2B Chinese OCR is weak** — small Chinese text in images is often missed or partially read.
- **hf-mirror.com downloads may stall** — monitor with `wget -c` or `curl -C -` for resume.
- **CMA fragmentation** doesn't affect model loading (uses CUDA carveout), but kernel driver pages remain pinned.
- **GPU idle frequency trap**: Always check GPU frequency before benchmarking. `sudo jetson_clocks` should be the first step when speed seems lower than expected.
