// 量 Jetson (UMA) 单次 cudaMalloc 上限 + 分块累积上限，并直接对照目标模型权重。
//
// 编译: /usr/local/cuda/bin/nvcc -arch=sm_87 -O2 -o cuda-malloc-ceiling cuda-malloc-ceiling.cu
//   （nvcc 常不在 PATH，用绝对路径；sm_87 = Orin）
//
// 跑（必须前台，且用无限制 scope —— 否则数字被 cgroup 截断成假值）:
//   systemd-run --user --scope -p MemoryMax=infinity -p MemoryHigh=infinity \
//     ./cuda-malloc-ceiling 5671      # 参数 = 目标模型权重 MB（27B-PTQ1_0 是 5671）
//
// 为什么分两种测法：llama.cpp 逐 tensor 分块分配，能拿到的总量比单次连续块多出约 800 MB。
// 拿单次值判「模型放不放得下」会误杀，拿分块值才对应真实部署。
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

static const size_t MB = 1ULL << 20;
static const size_t GB = 1ULL << 30;

// 真分配 + 分段写满，确认不只分配成功而且能落地
static bool try_alloc(size_t bytes, bool verbose) {
    void* p = nullptr;
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        if (verbose) printf("  %.2f GB  cudaMalloc 失败: %s\n", bytes / (double)GB, cudaGetErrorString(e));
        cudaGetLastError();
        return false;
    }
    const size_t step = 256 * MB;
    for (size_t off = 0; off < bytes; off += step) {
        size_t n = (bytes - off < step) ? (bytes - off) : step;
        cudaMemset((char*)p + off, 0, n);
    }
    cudaError_t e2 = cudaDeviceSynchronize();
    bool ok = (e2 == cudaSuccess);
    if (verbose)
        printf("  %.2f GB  cudaMalloc + 写满: %s%s\n", bytes / (double)GB,
               ok ? "OK" : "sync 失败", ok ? "" : cudaGetErrorString(e2));
    cudaFree(p);
    cudaGetLastError();
    return ok;
}

int main(int argc, char** argv) {
    size_t target_mb = (argc > 1) ? (size_t)atoi(argv[1]) : 0;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    size_t freem = 0, totalm = 0;
    cudaMemGetInfo(&freem, &totalm);
    printf("GPU: %s  sm_%d%d  UMA=%s\n", prop.name, prop.major, prop.minor,
           prop.unifiedAddressing ? "yes" : "no");
    printf("CUDA 视角: total %.3f GB / free %.3f GB\n", totalm / (double)GB, freem / (double)GB);

    // 自检：本次进程所在 cgroup 有没有内存上限，有就会污染结果
    printf("cgroup: ");
    fflush(stdout);
    FILE* f = fopen("/proc/self/cgroup", "r");
    if (f) { char b[256] = {0}; if (!fgets(b, sizeof b, f)) b[0] = 0; printf("%s", b); fclose(f); }
    printf("  (确认该 slice 的 memory.max == max，否则上限被截断)\n");

    // ---- 1. 粗扫找上界 ----
    printf("\n[1] 粗扫（1 GB 一档往上）\n");
    size_t ok_max = 0;
    for (size_t g = 1; g <= 8; g++) {
        if (try_alloc(g * GB, true)) ok_max = g * GB;
        else break;
    }
    if (!ok_max) { printf("  连 1 GB 都拿不到 —— 先查是不是被 cgroup 卡了\n"); return 1; }

    // ---- 2. 二分精确边界（32 MB 精度）----
    printf("\n[2] 二分精确边界（32 MB 精度）\n");
    size_t lo = ok_max, hi = ok_max + GB;
    while (hi - lo > 32 * MB) {
        size_t mid = lo + (hi - lo) / 2;
        mid = (mid / (32 * MB)) * (32 * MB);
        if (mid <= lo) break;
        if (try_alloc(mid, false)) lo = mid; else hi = mid;
    }
    printf("  单次 cudaMalloc 连续上限: %.3f GB (%zu MB)\n", lo / (double)GB, lo / MB);

    // ---- 3. 分块累积（llama.cpp 的实际分配模式）----
    printf("\n[3] 分块累积（768 MB/块，模拟 llama.cpp 逐 tensor 分配）\n");
    const size_t chunk = 768 * MB;
    void* blocks[128]; int n = 0;
    while (n < 128) {
        void* p = nullptr;
        if (cudaMalloc(&p, chunk) != cudaSuccess) { cudaGetLastError(); break; }
        cudaMemset(p, 0, chunk);
        blocks[n++] = p;
    }
    cudaDeviceSynchronize();
    size_t chunked = (size_t)n * chunk;
    printf("  拿到 %d 块 x 768 MB = %.2f GB (%zu MB)  <- 这个才是 llama.cpp 的天花板\n",
           n, chunked / (double)GB, chunked / MB);
    for (int i = 0; i < n; i++) cudaFree(blocks[i]);

    // ---- 4. 对照目标模型 ----
    if (target_mb) {
        printf("\n[4] 对照目标模型 %.0f MB\n", (double)target_mb);
        printf("  分块累积上限 : %zu MB\n", chunked / MB);
        if (chunked >= target_mb * MB)
            printf("  权重可放，余量 %.0f MB —— 还要再减 KV cache 和运行缓冲\n",
                   (double)(chunked - target_mb * MB) / MB);
        else
            printf("  放不下，仅权重就缺 %.0f MB（再加 KV cache 缺口更大）\n",
                   (double)(target_mb * MB - chunked) / MB);
    }
    return 0;
}
