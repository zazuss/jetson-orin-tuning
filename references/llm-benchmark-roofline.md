# 测「这台机器能跑多快」与 roofline 判瓶颈

用途：用户问「能到 N tok/s 吗」「算力怎么这么低」「瓶颈是带宽还是算力」「要不要换更大模型/换机器」时，用实测 + 换算回答，而不是形容词。

## 0. 测速前必须先锁频，否则测的是低频数

```bash
sudo nvpmodel -m 2        # MAXN_SUPER：GPU 1020 / CPU 1728 上限（重启保留）
sudo jetson_clocks        # 真正抬 EMC 到 3199 MHz（重启丢失，每次都要重跑）
sudo -n cat /sys/kernel/debug/bpmp/debug/clk/emc/rate          # 期望 3199000000
sudo -n cat /sys/devices/platform/gpu.0/devfreq/17000000.gpu/cur_freq  # 期望 1020000000
```

只跑 `nvpmodel -m 2` 不改 EMC：仍是 2133 MHz / 68 GB/s，2B 模型 decode 会掉三分之一。这个差别比任何 llama.cpp 参数都大。

## 1. 分开报 pp 和 tg

`pp`（prefill / prompt processing）和 `tg`（token generation）是两个完全不同的瓶颈，合成一个「t/s」没法判断。用 llama-bench：

```bash
D=~/.hermes/tools/llamacpp-cuda-11370-linux-arm64
cd $D && LD_LIBRARY_PATH=$D ./llama-bench \
  -m ~/models/Qwen3.5-2B-Q4_K_M.gguf -ngl 99 \
  -p 512 -n 128 -r 3
```

- `-p` 只测 prefill，`-n` 只测 decode，都给就会分两行报。
- 长上下文要另测 `-p 2048`（短 pp 会被 kernel 启动开销拉低，不代表真实长 prompt）。
- `-fa 1`（flash attention）、`-ub 1024` 在 2B/Q4 上**基本不改变结果**（1046→1060 / 30.4→30.3）。别把这些当调优空间。
- `-r 3` 起，单次抖动在 ±5% 以上。

确认真的全上 GPU 了：
```bash
LD_LIBRARY_PATH=$D ./llama-cli -m ~/models/x.gguf -ngl 99 -p "hi" -n 1 -v 2>&1 \
  | grep -iE 'offloaded|model buffer|graph splits|n_layer'
# 期望：offloaded 25/25 layers to GPU
```

## 2. roofline 换算（一个 python 就能出全部数）

```python
P=1.88e9;            # 参数量
W=1.280835840e9;     # gguf 文件字节数（KiB/GiB 前缀别混，见下）
cores=1024; gpu=1.02e9; bw=98e9; tg=32.81; pp=1162.43
fp16_peak = cores*gpu*2              # 2.09 TFLOPS（CUDA core，FP16）
print('decode GFLOPS', 2*P*tg/1e9, '占用', 2*P*tg/fp16_peak)
print('prefill TFLOPS', 2*P*pp/1e12, '占用', 2*P*pp/fp16_peak)
print('有效带宽 GB/s', W*tg/1e9, '占用', W*tg/bw)
print('带宽上限 tok/s', bw/W)
print('per-watt', tg/6.9)
print('50 tok/s 需要模型 <=', 0.42*bw/50/1e9, 'GB')   # 0.42 = 实测带宽效率
```

判据：

| 算力占用 | 带宽占用 | 结论 |
|---|---|---|
| 低（<20%） | 高（>70%） | 带宽受限 → 换更小/更低比特的模型，或提高 EMC |
| 高（>50%） | 低 | 算力受限 → 只能降参数/降比特 |
| **两者都低** | | **延迟受限**：小 batch 的 kernel 启动 + 反量化开销。这是单流 decode 的常态，调参救不了，只能加并发或换硬件 |

## 3. 本机基准点（Orin Nano Super 8GB，Qwen3.5-2B Q4_K_M 1.19 GiB / 1.88B 参数 / 25 层全 offload）

| 配置 | pp512 | tg128 | pp2048 |
|---|---|---|---|
| 25W 档 + EMC 3199 | 1046 | 30.4 | 1060 |
| **MAXN_SUPER + jetson_clocks** | **1141** | **32.8** | **1162** |

满载 64°C、整板 6.9W（连 25W 上限都没碰到 —— 功耗不是限制项，算力/kernel 才是）。

换算结果：decode 123 GFLOP/s = FP16 CUDA-core 峰值的 **5.9%**；有效带宽 41.6 GB/s = 98 GB/s 的 **42%**；带宽上限 77 tok/s；每瓦 4.7 tok/s/W。

## 4. 怎么回答「算力这么低的吗」

用户这么问时想要的是**判定**，不是安慰。按这个顺序给：

1. **先证伪「算力低」这个前提**：decode 只用掉 5.9% 的 FP16 峰值、42% 的带宽 —— 两样都没跑满，所以既不是算力瓶颈也不是带宽瓶颈，是**每 token 的固定开销**（25 层小矩阵乘 + Q4_K 反量化 + kernel 启动，每个 token 只有 18.8 亿次乘加，摊到 1024 个核上还没热身就结束了）。
2. **再证明算力真的存在**：prefill 1162 t/s = **4.37 TFLOP/s，超过 CUDA-core FP16 峰值 2.09 TFLOPS** —— 说明大 batch 时走了 Tensor Core 路径。算力在那儿，只是没喂给它批量。
3. **给个好看的效率数**：4.7 tok/s/W（桌面独显同款模型是三位数 t/s 但百瓦级功耗）。
4. **把「要 N tok/s」变成模型尺寸问题**：按实测 42% 带宽效率反推，50 tok/s 需要模型 ≤ 0.82 GB（约 1.2B Q4）。
5. **给一条可行方向**：单流到不了就测并发——`llama-server --parallel N` 跑 N 路并发看**总**吞吐，而不是单路 tok/s。理由是 prefill 已证明 tensor core 能在批量下跑满（推理而非实测结论：本机尚未跑并发基准，报数前先实际测一遍，别直接断言「并发能翻几倍」）。

**别说「算力就是这么低」，也别建议换 NX**（带宽几乎一样，见主文件）。

## 5. 容易算错的地方

- **`GB` vs `GiB`**：模型文件 1,280,835,840 B = 1.19 GiB = 1.28 GB。用 GiB 算带宽上限得 77、用 GB 得 83 —— 两个都能报，但要说清口径，别中途换。
- **CUDA 的 `memoryClockRate` 不能算带宽**（Jetson 上返回无关时钟，会算出 19.6 GB/s 这种离谱值）。带宽只用 EMC 频率：`EMC MHz × 2 × 128 / 8`。
- **prefill 超过 CUDA-core 峰值不是测错**，是 tensor core 生效的证据，别当 bug 去「修正」。
- **别把 tok/s 差异归给散热**：满载 64°C 远低于 85°C 阈值、功耗 6.9W 远低于 25W 上限，散热和功耗都不是变量。
