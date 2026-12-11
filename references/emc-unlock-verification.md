# Orin Nano Super：EMC 解锁验证（重刷 BCT 后必做）

## 背景

Orin Nano **非 Super** 的 BCT 把 EMC 硬锁在 2133 MHz（实测 68.3 GB/s 上限）。
刷 `jetson-orin-nano-devkit-super.conf` 的 BCT（JetPack 7 / L4T r39.2.1）后上限应变为 3199 MHz（102.4 GB/s）。
**软办法切不开**：nvpmodel 切 25W、写 sysfs、重应用 DTB 都无效 —— 只有重刷 BCT。

### 🔑 根因（实测坐实）：EMC 频率表在 QSPI 的 BCT / BPMP 设备树里，APT 升级刷不到它

**`/etc/nvpmodel.conf` 只能从 BPMP 实际暴露的档位里挑。**
旧系统（apt 一路升到 r36.4.7）的 nvpmodel 表写着「25W → 3199」，**但 BPMP 手上根本没有 3199 这一档** →
`nvpmodel_clk_cap/emc` 被夹到 2133，切模式没用、加压也没用。
**症状就是这个：「四档配置值全不生效，EMC 硬锁 2133」。**

**为什么 apt 升级不行：EMC 频率表不在 rootfs 里，在 QSPI 的 BCT。APT 不会刷 QSPI。**
判据：全刷后用 `grep TNSPEC /etc/nv_boot_control.conf`，应看到 `...-jetson-orin-nano-devkit-super-`；
`tr -d '\0' < /proc/device-tree/model` 应看到 `... Developer Kit Super`；
`/proc/device-tree/compatible` 应含 `nvidia,p3768-0000+p3767-0005-super`。

**实测前后对照（同一个 SM 内核，只换 EMC）：**

| | 系统 | EMC 上限 | 引脚理论 | SM 内核实测 |
|---|---|---|---|---|
| 刷前 | L4T r36.4.7 / 内核 5.15 | 2133 MHz | 68.3 GB/s | 59.5 GB/s（87%）|
| 刷后 | L4T r39.2.1 / 内核 6.8.12 | 3199 MHz | 102.4 GB/s | 90.0 GB/s（88%）|
| 刷后 | 同上，cudaMemcpy | 3199 MHz | 102.4 GB/s | **98.0 GB/s（96%）**|

**效率一致（87% vs 88%）→ 除了 EMC 频率，什么都没变；带宽 +51% 与 EMC +50% 吻合。**

## 三个独立读数（互相印证，缺一不可）

```bash
cat /sys/kernel/nvpmodel_clk_cap/emc      # 锁：2133=未解 / 3199(或 -1)=已解
cat /sys/class/devfreq/bwmgr/max_freq     # 上限
sudo jetson_clocks --show | grep -i emc   # MaxFreq
cat /sys/class/devfreq/bwmgr/available_frequencies   # 应含 3199
```
⚠️ **`/sys/kernel/nvpmodel_clk_cap/emc` 在 JetPack 7 上仍存在且用户可读**（`-rw-rw-r--`）。
早期误判它“不存在”，原因是用 `sudo -n cat` 在无免密 sudo 的机器上静默失败 —— **读不到先怀疑权限，别怀疑路径。**

## 必须加压才能判定（空闲读数没意义）

EMC 由 `bpmp-bwmgr` governor 按带宽需求调频，**空闲时永远停在 2133**。
❌ **CPU 内存负载压不上去**（OpenMP 的 read/reduce 循环不够，实测 60 秒采样全是 2133）。
✅ **必须用 GPU 流式内核**（读+写大数组），一压就顶到 3199。
```bash
nvidia-smi  # 无此工具，用 /sys/class/devfreq/17000000.gpu/cur_freq 看 GPU 频率
```

## GPU 带宽基准（sm_87）

编译：`/usr/local/cuda/bin/nvcc -O3 -arch=sm_87 -o gpubw gpubw.cu`
内核：`float4` 流式读写，工作集 ≥1 GiB/缓冲区（远超 L2），`blocks = SM数×8`，预热后再计时。
**每轮吞吐 = 2×缓冲区大小 / 单轮耗时**（读+写都要算）。

**基线参考值（Orin Nano Super 8GB，官方标称带宽 102 GB/s）：**

| 测量方式 | 路径 | 峰值 | 占官方 102 |
|---|---|---|---|
| SM 流式内核（float4 读+写） | SM 发访存请求 | 90.0 GB/s | 88% |
| cudaMemcpy 单路 | 拷贝引擎/DMA | 96.5 GB/s | 95% |
| cudaMemcpy 8 路并发 | 拷贝引擎/DMA | **97.9 GB/s** | **96%** |

⚠️ **同一次测量里 EMC 都是 3199 MHz，差别只在「谁在发请求」——不要把 SM 内核的 88% 当成硬件天花板。**
SM 路径要过 L2/MMU/页表遍历，还会被写分配（write-allocate）多占一份带宽；拷贝引擎路径更直。
**要报“这台机器的内存带宽”就用 cudaMemcpy 并发；要测“GPU 计算实际能拿到多少”才用 SM 内核。**

**判据：带宽应与 EMC 频率同比例变化（+50% → +51%）。若 EMC 拉满而带宽不涨，先换测量路径再怀疑硬件。**
⚠️ 对比时一定要同一路径：SM 内核比 SM 内核（解锁前 59.5 → 解锁后 90.0，+51%），别拿 SM 内核的旧值比 DMA 的新值。

## 🔴 计时坑（踩过两次，数字全错）

**用 `cudaEventElapsedTime` 计时时，事件对必须在同一次测量的两端，不能用「循环开始前记的 t0」：**
```c
// ❌ 错：ms 是从 t0 起的累计值，却当单轮耗时用
cudaEventRecord(t0);
while (1) { kernel<<<...>>>(); cudaDeviceSynchronize();
            cudaEventRecord(t1); cudaEventElapsedTime(&ms, t0, t1);   // 累计！
            gbs = 2*bytes/(ms/1000)/1e9; total += gbs; }   // 越跑越小

// ❌ 也错：两个相邻 event 之间耗时恒为 0，`if (ms >= secs) break` 永不成立 → 死循环

// ✅ 对：每轮独立计时 + 用独立 start 事件算总时长退出
cudaEventRecord(tstart);
while (1) { cudaEventRecord(t0); kernel<<<...>>>(); cudaDeviceSynchronize();
            cudaEventRecord(t1); cudaEventSynchronize(t1);
            cudaEventElapsedTime(&ms, t0, t1);
            gbs = 2.0*bytes/(ms/1000.0)/1e9;
            cudaEventElapsedTime(&tot, tstart, t1);
            if (tot/1000.0 >= secs) break; }
```
**症状识别：报告“平均 0.5 GB/s、峰值 61.4 GB/s”这种量级就是累计/单轮混了 —— 平均值远低于峰值本身就不合理。**
⚠️ 第一轮含显存分配缺页/冷启动开销，**必须先跑一轮预热再计时**。

## 其他坑
- `pkill -f <路径>` 会匹配到自己 shell 的命令行（命令行里含该字符串）**把自己杀掉** → 用 `pkill -x <进程名>`
- 内存压力程序要 `gcc -O2 -fopenmp`，只给 `-O2` 会 `undefined reference to 'omp_get_max_threads'`
- `gpu` 的 devfreq 节点是 `/sys/class/devfreq/17000000.gpu/`，不是按名字找得到
