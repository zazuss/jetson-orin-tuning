# VMM Split-Buffer Patch: Exact Code Changes

## Problem

`GGML_CUDA_VMM_BUFFERS=1` only works for **compute buffers** (via `ggml_backend_cuda_buffer_type_alloc_buffer` at line 875). **Weight tensors** use a separate allocator (`ggml_backend_cuda_split_buffer_init_tensor` at line 1068) that calls `cudaMalloc` directly at line 1101, consuming the NvMap budget and leaving none for the compute buffers.

## Root Cause

Two allocation paths exist in `ggml/src/ggml-cuda/ggml-cuda.cu`:

| Path | Function | Allocation | VMM? |
|------|----------|-----------|------|
| Compute buffers | `ggml_backend_cuda_buffer_type_alloc_buffer` (L875) | `cudaMalloc` | ✅ Line 899 attempts VMM first |
| **Weight tensors** | `ggml_backend_cuda_split_buffer_init_tensor` (L1068) | `cudaMalloc` via `ggml_cuda_device_malloc` | ❌ No VMM path |

The VMM buffer structs (`ggml_cuda_vmm_buffer`, `ggml_cuda_vmm_alloc_buffer`, `ggml_cuda_vmm_free_buffer`) already exist at lines 604-670 — they just weren't wired into the split buffer path.

## Changes (2 hunks in ggml-cuda.cu)

### Hunk 1: Split Buffer Context (Destructor + VMM Tracking)

**Around line 1035**, modify `ggml_backend_cuda_split_buffer_context`:

```cpp
struct ggml_backend_cuda_split_buffer_context {
    ~ggml_backend_cuda_split_buffer_context() {
        for (size_t i = 0; i < tensor_extras.size(); ++i) {
            ggml_tensor_extra_gpu * extra = tensor_extras[i];
            for (int id = 0; id < GGML_CUDA_MAX_DEVICES; ++id) {
                for (int64_t is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
                    if (extra->events[id][is] != nullptr) {
                        CUDA_CHECK(cudaEventDestroy(extra->events[id][is]));
                    }
                }
                if (extra->data_device[id] != nullptr) {
#if defined(GGML_USE_VMM)
                    if (i < vmm_buffers.size() && vmm_buffers[i][id].valid) {
                        ggml_cuda_vmm_free_buffer(&vmm_buffers[i][id]);
                    } else
#endif
                    {
                        CUDA_CHECK(cudaFree(extra->data_device[id]));
                    }
                }
            }
            delete extra;
        }
    }

    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
#if defined(GGML_USE_VMM)
    std::vector<std::array<ggml_cuda_vmm_buffer, GGML_CUDA_MAX_DEVICES>> vmm_buffers;
#endif
};
```

### Hunk 2: init_tensor — Try VMM First

**Around line 1097**, replace the `cudaMalloc` call:

Before:
```cpp
ggml_cuda_set_device(id);
char * buf;
CUDA_CHECK(ggml_cuda_device_malloc((void**)&buf, size, id));
```

After:
```cpp
ggml_cuda_set_device(id);

#if defined(GGML_USE_VMM)
while (ctx->vmm_buffers.size() < ctx->tensor_extras.size()) {
    ctx->vmm_buffers.push_back({});
}
#endif

char * buf;
bool vmm_ok = false;

#if defined(GGML_USE_VMM)
if (getenv("GGML_CUDA_VMM_BUFFERS") != nullptr &&
    ggml_cuda_info().devices[id].vmm) {
    ggml_cuda_vmm_buffer vmm_buf;
    CUresult vr = ggml_cuda_vmm_alloc_buffer(&vmm_buf, size, id);
    if (vr == CUDA_SUCCESS) {
        buf = (char *)vmm_buf.addr;
        vmm_ok = true;
        ctx->vmm_buffers.back()[id] = vmm_buf;
    } else {
        static bool warned = false;
        if (!warned) {
            const char *es = nullptr;
            cuGetErrorString(vr, &es);
            GGML_LOG_WARN("%s: VMM alloc of %.2f MiB on device %d failed (%s); "
                          "falling back to cudaMalloc for weight tensors\n",
                          __func__, size / 1024.0 / 1024.0, id, es ? es : "?");
            warned = true;
        }
    }
}
#endif
if (!vmm_ok) {
    CUDA_CHECK(ggml_cuda_device_malloc((void**)&buf, size, id));
}
```

## Verification

After building (incremental: `cd build && make -j2 llama-server`):

```bash
echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
GGML_CUDA_VMM_BUFFERS=1 ./bin/llama-server \
  -m /home/orin/models/ministral-3-3B-Q4_K_M.gguf \
  --no-mmap -c 2048 -ngl 99 --port 18080
```

Expected log signals:
- Model weights load without NvMap errors
- KV cache allocation succeeds (no `cudaMalloc failed: out of memory`)
- Server starts listening

## Diagnostics if Still Failing

1. Run the standalone VMM test first (see SKILL.md — VMM Diagnostic Test section)
2. If cuMemCreate works in isolation but fails inside llama-server: check for NvMap budget exhaustion from prior runs — `sudo modprobe -r nvgpu && sudo modprobe nvgpu` resets it
3. If `device_vmm` is false: check `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` — add a debug print around line 233 of ggml-cuda.cu
4. If weights still won't fit: try a smaller model or quant (Q3_K_M instead of Q4_K_M)
