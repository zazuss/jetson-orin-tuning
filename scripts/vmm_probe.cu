// vmm_probe.cu — Standalone CUDA VMM diagnostic for Jetson Orin
// Compile: PATH=/usr/local/cuda/bin:$PATH nvcc -o /tmp/vmm_probe vmm_probe.cu -lcuda
// Run: /tmp/vmm_probe
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>

int main() {
    int dev_vmm = 0;
    CUdevice device;
    CUresult r;
    size_t granularity = 0;

    r = cuInit(0);
    if (r != CUDA_SUCCESS) { printf("FAIL: cuInit failed: %d\n", r); return 1; }

    r = cuDeviceGet(&device, 0);
    if (r != CUDA_SUCCESS) { printf("FAIL: cuDeviceGet failed: %d\n", r); return 1; }

    r = cuDeviceGetAttribute(&dev_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device);
    printf("VMM supported: %s (ret=%d)\n", dev_vmm ? "YES" : "NO", r);
    if (!dev_vmm) { printf("FAIL: VMM not supported by device\n"); return 1; }

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;

    r = cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
    printf("VMM granularity: %zu bytes (%.2f MiB), ret=%d\n",
           granularity, granularity/1024.0/1024.0, r);
    if (r != CUDA_SUCCESS) { printf("FAIL: cuMemGetAllocationGranularity failed\n"); return 1; }

    size_t sizes[] = {64ULL*1024*1024, 128*1024*1024, 256*1024*1024,
                      512*1024*1024, 1024*1024*1024, 2ULL*1024*1024*1024};
    int all_ok = 1;
    for (int i = 0; i < 6; i++) {
        size_t sz = sizes[i];
        size_t aligned = ((sz + granularity - 1) / granularity) * granularity;
        CUmemGenericAllocationHandle handle;
        r = cuMemCreate(&handle, aligned, &prop, 0);
        printf("cuMemCreate(%5.0f MiB): ", sz/1024.0/1024.0);
        if (r == CUDA_SUCCESS) {
            printf("OK! handle=%llu\n", (unsigned long long)handle);
            cuMemRelease(handle);
        } else {
            const char *err = "?";
            cuGetErrorString(r, &err);
            printf("FAILED: %s (code=%d)\n", err, r);
            all_ok = 0;
        }
    }

    for (int i = 0; i < 6; i++) {
        size_t sz = sizes[i];
        void *ptr;
        cudaError_t ce = cudaMalloc(&ptr, sz);
        printf("cudaMalloc(%5.0f MiB): ", sz/1024.0/1024.0);
        if (ce == cudaSuccess) {
            printf("OK! ptr=%p\n", ptr);
            cudaFree(ptr);
        } else {
            printf("FAILED: %s\n", cudaGetErrorString(ce));
            all_ok = 0;
        }
    }

    printf("\n--- NvMap budget: cudaMalloc 128 MiB chunks ---\n");
    size_t total = 0;
    for (int i = 0; i < 20; i++) {
        void *p;
        cudaError_t ce = cudaMalloc(&p, 128ULL*1024*1024);
        if (ce == cudaSuccess) {
            total += 128;
            printf("  chunk %2d: OK (total %zu MiB)\n", i+1, total);
        } else {
            printf("  chunk %2d: FAILED at %zu MiB total (%s)\n",
                   i+1, total, cudaGetErrorString(ce));
            break;
        }
    }

    printf("\n=== VERDICT: %s ===\n", all_ok ? "PASS (VMM healthy)" : "FAIL (VMM broken)");
    return all_ok ? 0 : 1;
}
