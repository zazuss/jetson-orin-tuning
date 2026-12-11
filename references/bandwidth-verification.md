# 带宽核对：标称数字在什么条件下才成立

用户会明确要求"不要数字，要实际的"。标称带宽是**条件值** —— 不先证明那个条件成立，引用它就是空话。
本文件是核对流程。用户对测量方法很敏感，会直接推翻错误的测量（原话："cpu跑什么，肯定是gpu跑啊"、"你没开super模式吧"），**两次都是他对**。

## 一、先核对 EMC 频率，再看带宽

Orin Nano Super 的 102 GB/s 只在 **EMC 跑在 3199 MHz** 时成立。够不着就是 68 GB/s。

```bash
# 当前 / 硬件上限
sudo -n cat /sys/kernel/debug/bpmp/debug/clk/emc/rate      # 实测本机: 2133000000
sudo -n cat /sys/kernel/debug/bpmp/debug/clk/emc/max_rate  # 实测本机: 3199000000

# 真正生效的 cap 节点（nvpmodel 写进去的）
cat /sys/kernel/nvpmodel_clk_cap/emc   # 实测本机: 2133000000

# 电源模式 + 各时钟上限一览
sudo -n jetson_clocks --show           # 看 NV Power Mode / EMC MaxFreq / FreqOverride

# 配置文件里各档位声明了什么
grep -n -B2 -A3 'EMC MAX_FREQ' /etc/nvpmodel.conf
```

**换算（EMC 读数 × 2 = LPDDR5 MT/s）**：

| EMC rate | LPDDR5 | 128-bit 带宽 | 说明 |
|---|---|---|---|
| 2133 MHz | 4266 MT/s | **68.3 GB/s** | 本机实测所在档 —— **低于官方规格** |
| 3199 MHz | 6398 MT/s | **102.4 GB/s** | 官方法定档（Orin Nano 8GB 与 NX 均标此值） |

⚠️ **别用 CUDA 的 `memoryClockRate` 算带宽** —— Jetson 上它报的是无关时钟（实测算出 19.6 GB/s，错）。用 tegrastats 的 `EMC_FREQ` 或上面的 bpmp debugfs 节点。

## 二、本机实测状态（2026-10-13，L4T 36.4.7）

**MAXN_SUPER 下 EMC 没到 3199。** `nvpmodel.conf` 里各档位的 EMC 声明：

```
POWER_MODEL ID=0 (15W)       EMC MAX_FREQ 2133000000
POWER_MODEL ID=1 (25W)       EMC MAX_FREQ 3199000000   ← 显式锁到最高
POWER_MODEL ID=2 (MAXN_SUPER) EMC MAX_FREQ -1           ← "不限制"
POWER_MODEL ID=3 (7W)        EMC MAX_FREQ 2133000000
< PM_CONFIG DEFAULT=2 >                                  ← 默认就是 MAXN_SUPER
```

**矛盾**：MAXN_SUPER 声明 `-1`（不限制），但运行时 `nvpmodel_clk_cap/emc` = 2133000000，实测 EMC 稳定 2133 MHz。
持续 1GB 内存负载 28 秒采 14 次，一次都没升；后又在 GPU 压测下每 0.3 秒采 40 次，峰值仍是 2133。

**四档全试过**：`sudo nvpmodel -m 1`（25W，配置里显式写 `EMC MAX_FREQ 3199000000`）切过去后 `rate` 依旧 2133，`nvpmodel -q` 确认已切到 25W。**即「换一个声明了 3199 的档位」也拉不动 EMC** —— 这排除了「选错档位」这条解释，`nvpmodel.conf` 里那几行 `EMC MAX_FREQ` 对运行时无效。

⚠️ **测量铁律：`emc/rate` 是瞬时值，两个方向都会骗人。**
- 空载读到 2133 **本身不能**下「被锁」的结论；
- 但反过来，「空载读数不可信」**也不能**拿来推翻结论——别用它翻案。

唯一的判据是**带载采样**：压测跑起来，在负载期间连续采样 `rate`，看峰值。
```bash
(sudo -n timeout 45 /home/orin/gpubw > /tmp/gpubw_out.txt 2>&1 &)
for i in $(seq 1 40); do sudo -n cat /sys/kernel/debug/bpmp/debug/clk/emc/rate; sleep 0.3; done
```
**只凭空载读数下结论、或只凭「空载不可信」翻案，两个方向都会错。**

同时 CPU **是** Super 档（满载 1728 MHz；原版上限 1497.6）。所以是"CPU 升了、EMC 没升"，不是整个 Super 没生效。

## 二·五、定性：官方口径说 102，那就是配置缺失不是硬件限制

⚠️ **别信中文二手报道的规格表。** 一度以为"Orin Nano 就是 68 GB/s，102 是 Orin NX 的"，被 NVIDIA 官网规格表直接推翻：

```
Jetson Orin Nano Super Developer Kit → 8GB 128-bit LPDDR5 → 102 GB/s
Jetson Orin Nano 8GB                 → 8GB 128-bit LPDDR5 → 102 GB/s
Jetson Orin Nano 4GB                 → 4GB  64-bit LPDDR5 →  51 GB/s
Jetson Orin NX 8/16GB                → 128-bit LPDDR5     → 102.4 GB/s
Jetson AGX Orin 32/64GB              → 256-bit LPDDR5     → 204.8 GB/s
```

反推自洽：8GB=128-bit 跑 102 GB/s → 6400 MT/s → EMC 3200 MHz，与 debugfs `max_rate=3199` 完全吻合；4GB=64-bit 跑 51 GB/s 的位宽换算也对得上。

官方 Super 公告同样明说：**「Jetson Orin Nano 系列模组…内存带宽增加了 50%」** → 68 × 1.5 = 102。**所以本机 68 GB/s 是配置缺失，不是颗粒额定。**

## 二·六、软办法全部无效（别再试）

用户同意后实测过，三条全败 —— **写进去不报错，但内核直接忽略**：

```bash
# ① 写 cap 节点：tee 退出码 0（无报错），读回仍是 2133000000
echo 3199000000 | sudo -n tee /sys/kernel/nvpmodel_clk_cap/emc
cat /sys/kernel/nvpmodel_clk_cap/emc          # → 2133000000  未变

# ② 重新应用电源档位：无效
sudo -n nvpmodel -m 2 && sleep 2
sudo -n cat /sys/kernel/debug/bpmp/debug/clk/emc/rate   # → 2133 MHz  未变

# ③ 设备树里根本没有 EMC 频率表（只有控制器定义）
dtc -I dtb -O dts /boot/dtb/kernel_tegra234-p3768-0000+p3767-0005-nv-super.dtb 2>/dev/null | grep -A4 'tegra234-emc'
# → 只有 compatible/reg/interrupts/clocks，没有频率表
```

**机制**：EMC 的 DVFS 频率表在 bootloader 的 **BCT**（刷机时写入）里，不在内核 DTB、也不受 nvpmodel 的 cap 节点控制。**判据是"写 sysfs 是否报错"会骗人 —— 必须读回验证。**

## 二·七、唯一官方路径：用 super 刷机配置重刷

```bash
# 看本机当初是用哪份刷机配置刷的
cat /etc/nv_boot_control.conf     # → TNSPEC ...-jetson-orin-nano-devkit-super-
```

官方 FAQ + 论坛公告原文：
- **「新的电源模式仅在使用新的刷机配置时可用…要使用的新的刷机配置如下：`jetson-orin-nano-devkit-super.conf`」**
- **「通过此方法（APT）从 JetPack 6.0/6.1 升级到 JetPack 6.2 不会启用超级模式，因为源构建不支持超级模式」**
- 刷完 `sudo nvpmodel -m 2`（Orin Nano）/ `-m 0`（Orin NX）启用 MAXN SUPER

⚠️ **本机形态是混合的**：DTB 是 `-nv-super`、TNSPEC 写着 super、bootloader 包 36.4.7、CPU(1728)/GPU(1020) 都在 Super 档 —— **只有 EMC 没跟上**；且 apt 历史有 `apt-get install -y nvidia-jetpack`。别只看 TNSPEC 就断定"已经是 super 了"。

⚠️ **代价必须说在前面**：重刷 = 格式化 NVMe = **丢 state.db/记忆/Python env 全部环境**。动手前备份必须先拷离本机盘（`scp` 到用户 PC）。升级到 JP7.x 同理 —— 那条路会把 super BCT 一起写上，但一样格盘。

**报告时的正确结论**：不是"硬件做不到"，是"差一次重刷"，而重刷的代价要不要付是用户的决定 —— 这是钱/时间账，不是技术账。

## 三、测 GPU，不测 CPU

**推理在 GPU 上跑，CPU 带宽数字对用户毫无意义。** 实测对比（同一台机器、同一时刻）：

| 侧 | 流式读 | 占当前 EMC 档 |
|---|---|---|
| CPU（6×A78AE，多线程） | 21.9 GB/s | 32% |
| **GPU（sm_87）** | **59.5 GB/s** | **87%** |
| GPU 纯写 | 64.3 GB/s | 94% |
| GPU D2D 拷贝 | 58.7 GB/s | 86% |

CPU 只有 32% 是正常的 —— 6 个核的内存级并行度（MLP）填不满 128-bit 总线的流水线。**别把这个当作机器性能结论。**

## 四、把"实测只有标称一半"拆成因子

不要停在"打对折"这个印象上。拆开：

```
实测 / 标称 = (访问效率) × (频率比例)
59.5 / 102.4 = (59.5/68.3) × (68.3/102.4) = 0.871 × 0.667 = 58.1%  ✅
```

- **访问效率 87%** = GPU 侧正常水平（DRAM 刷新、总线换向、行激活开销）
- **频率比例 67%** = EMC 没跑到最高档 ← **这才是真正丢的那块**

这个分解直接指出该修哪里。只说"实测比标称慢一半"会把一个可定位的配置问题说成玄学。

**推理速度换算**：`tok/s ≈ 带宽 ÷ 权重GB` 只是**绝对上限**，不是预测值 —— 单流解码在这颗 GPU 上够不着它（实测生成时 GPU 占用 94% 而 EMC 只 43%，卡在反量化算力，见 `decode-throughput-limits.md`）。当天花板用：3B Q4（2.0GB）按标称 102.4 GB/s 最多 51 tok/s，按本机实测 98 GB/s 最多 49 tok/s。

## 五、探针源码

### GPU 带宽（放 `~/gpubw.cu`）

```bash
/usr/local/cuda/bin/nvcc -O3 -arch=sm_87 -o gpubw gpubw.cu   # nvcc 不在 PATH，用全路径
./gpubw
```

要点：`float4` 向量化访问；工作集 ≥256MB 以爆掉 2MB L2；块数取满 SM；用 `cudaEvent` 计时；跑多轮取稳定值。单次 kernel 只看内存吞吐（读/写/D2D 分别测），别混入计算。

### CPU 带宽（放 `~/membw.c`）

```bash
gcc -O2 -fopenmp -o membw membw.c && ./membw
```

要点：分工作集尺寸跑（8/64/256/768 MB）看缓存拐点；`-fopenmp` 多线程；读/写/拷贝分开。

### 持续负载探针（放 `~/memload.c`）

```bash
gcc -O2 -fopenmp -o memload memload.c && ./memload 45
```

用途：跑 45 秒持续内存流量，**同时采样 EMC 频率**，用来区分"空载降频"和"被锁在低频"。

## 六、测量陷阱

- **`pkill -f <关键字>` 会杀掉自己的 shell** —— 如果关键字出现在当前命令行里（例如命令本身含 `membw`），它把自己也匹配上，整个调用被 SIGTERM 掉（表现为 exit -15、无输出）。用 `pgrep -x <精确进程名>` 拿 PID 再 `kill <PID>`。
- **终端工具不接受 `&` 后台化** —— 要后台跑负载用 `background=true`，然后在**另一个**调用里采样；写在一个命令里会被直接拒绝。
- **采样循环里做浮点换算要用参数展开 `/1000000` 或 python，别用 `bc`** —— 取不到值时 `bc` 收到空串会刷一屏 `(standard_in) syntax error`，把真正的输出淹掉。
- **短突发负载测不出真实可持续带宽** —— 45 秒持续混合负载实测 14.3 GB/s，比突发流式读的 21.9 更低（读写换向开销 + 其它服务同时抢总线）。LLM 推理是持续负载，该用低的那组数。
