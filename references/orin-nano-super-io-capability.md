# Orin Nano Super 本机 I/O 能力实测（2026-10-10）

回答「这块板子网口多快 / 哪个接口最快 / 能不能上万兆 / 还有没有扩展余量」这类**前提式提问**时用。
用户习惯先抛一个技术前提再问（"是万兆网口吧？"），**先验证前提对错，再往下答** —— 顺着前提答会一起错。

## 一句话结论
- **网口是千兆，不是万兆。** 万兆在 NVIDIA 这边是 **AGX Orin 载板**的规格（官方写 `Gigabit Ethernet + up to 10 GbE`）。
- **对外接口里最快的是 USB 3.2 Gen 2**（4×Type-A，10 Gbps）；**整体最快的是 M.2 NVMe**（PCIe Gen3 x4）。

## 接口清单（实测）

| 接口 | 型号 / 链路 | 理论 | 实测 |
|---|---|---|---|
| 千兆网口 RJ45 | Realtek **RTL8111/8168/8411 Gigabit**，驱动 `r8168`，接口 `enP8p1s0` | 1 Gb/s = 125 MB/s | ~118 MB/s |
| USB Type-A ×4 | USB **3.2 Gen 2**，xHCI root hub 报 `10000 Mbps / version 3.10` | 10 Gb/s = 1.25 GB/s | ~950 MB/s |
| USB-C ×1 | **仅调试/烧录，USB 2.0** | 480 Mb/s = 60 MB/s | ~40 MB/s |
| M.2 Key M | NVMe，PCIe **Gen3 x4**（8.0 GT/s ×4） | 31.5 Gb/s = 3.94 GB/s | 裸设备 1.7 GB/s |
| M.2 Key E | WiFi，RTL8822CE（PCIe x1） | — | — |

相对千兆的倍数：NVMe 实测 **14.4×**，USB 3.2 Gen2 实测 **8.1×**。

## ⚠️ 头号陷阱：虚拟接口的 `speed=10000` 不是物理能力

`cat /sys/class/net/*/speed` 遍历时，**`docker0`、`veth*`、`br-*` 会报 `10000`** —— 那是**内核给虚拟网桥/虚拟网卡设的默认值**，跟硬件毫无关系。
真实物理口在没插线时报 `-1`。

**只看这一个命令会把千兆板子误判成万兆。** 判物理网卡能力要看芯片：
```bash
lspci -nn | grep -i ethernet          # Realtek RTL8111/8168/8411 ... Gigabit Ethernet [10ec:8168]
ethtool enP8p1s0 2>/dev/null | grep -E 'Speed|Duplex'
```
同理 USB 判代数看 `version` 字段，不看名字：
```bash
cat /sys/bus/usb/devices/usb2/speed    # 10000 Mbps
cat /sys/bus/usb/devices/usb2/version  # 3.10  → USB 3.2 Gen 2
```
**别把 USB 3.2 Gen 2 叫成 "USB 3.0"** —— 3.0 是 5 Gbps，差一倍。

## 实测吞吐的两个陷阱

**① 裸设备 ≠ 文件级。** 这块盘（MAXIO MAP1202 主控，**无 DRAM 缓存、靠 HMB**）裸设备顺序读 **1.7 GB/s**，读实际文件只有 **470-670 MB/s**。差 3 倍。**别拿裸设备数当文件传输预期。**

**② 虚拟盘别算进来。** `lsblk` 里的 `loop*` / `zram*` 是 snap 挂载和内存盘，不是存储设备。

## 存储槽位盘点：能不能加卡、加了有什么用

用户问「是不是还有 emmc 槽 / 要不要装卡试试」时，**先核设备树，别按型号名猜**——同一块载板上两个 mmc 控制器用途完全不同：

```bash
ls -d /proc/device-tree/bus@0/mmc@*          # 有几个控制器
for m in /proc/device-tree/bus@0/mmc@*; do
  echo "$m status=$(tr -d '\0' < $m/status 2>/dev/null) no-mmc=$([ -e $m/no-mmc ] && echo Y || echo N)"
  ls $m | tr '\n' ' '; echo
done
lsblk; ls /dev/mmcblk* 2>/dev/null
```

实测（本机）：

- `mmc@3400000` **status=okay**，属性带 `no-mmc` / `no-sdio` / `cd-gpios` / `bus-width=4`，速率模式 `sd-uhs-sdr104|ddr50|sdr50|sdr25` → **microSD 槽**，已注册为 mmc0。`no-mmc` 是硬约束：这个槽只认 SD 协议器件，插 eMMC 器件也不认。
- `mmc@3460000` **status=disabled**，属性是 eMMC 5.1 全套（`mmc-hs400-1_8v`、`mmc-hs400-enhanced-strobe`、`mmc-hs200-1_8v`、`mmc-ddr-1_8v`、`supports-cqe`）→ **eMMC 控制器在、但被关掉**，说明这颗 module 没焊 eMMC。系统里没有任何 `/dev/mmcblk*`。
- M.2 Key M 已被系统盘占死：`nvme0n1` 238.5G（PUSKILL 256GB / MAXIO MAP1202），根分区 233G、可用 134G。

结论口径：

- **SD 卡只能当仓库，不能当加速器。** SDR104 顺序 ~104 MB/s、随机 4 KiB IOPS 几千，而 KV cache 分层要的是队列深度 256–2048 的并行小请求，差三个数量级；`no-mmc` 也决定了它走不了 NVMe 命令路径。
- **别把持续写的库放 SD 卡**（`state.db`、vsearch 的 `index.db`）：小写频繁，卡容易坏块。放模型权重、定期备份是合理用途。
- 想验证「长上下文够不够」不要加硬件：直接调 `-c` 配 `-ctk/-ctv q4_0`，零成本（见 `long-context-memory-budget.md`）。

## PCIe 余量与扩展

```bash
for p in /sys/bus/pci/devices/*/; do
  cls=$(cat $p/class 2>/dev/null)
  [ "${cls:0:4}" = "0x06" ] && echo "$(basename $p) 现=$(cat $p/current_link_speed) $(cat $p/current_link_width) 最大=$(cat $p/max_link_speed) $(cat $p/max_link_width)"
done
```

实测三块 PCIe 根端口：**Gen3 x4**（现给 M.2 NVMe）+ 两个 **x1/x2**（一个给 WiFi，一个给有线网卡）。

带宽换算（Gen3 用 128b/130b 编码）：`8.0 GT/s × 4 × 128/130 = 31.5 Gb/s = 3.94 GB/s`。
**万兆只要 10 Gb/s = 1.25 GB/s，带宽富余 3.2 倍** —— 想上万兆卡的不是带宽，是**没槽（NVMe/WiFi 已占满）+ 载板没做**。

## 想比千兆快：USB 网卡路线（未实测，买前自核）

**不用改载板**：USB 3.2 Gen 2 有 1.25 GB/s 余量，2.5G（312 MB/s）和 5G（625 MB/s）网卡都装得下。
市面价（搜索快照）：绿联 2.5G ¥119 / 华硕 2.5G ¥114。

**⚠️ 买前必须查驱动 —— 这一步省掉会买到一个不认的网卡。**
```bash
modinfo r8152 | grep '^alias' | grep -c 8157    # 本机 v1.12.13 → 0
modinfo r8152 | grep '^alias' | grep -oE 'p8[0-9]{3}' | sort -u   # 认: 8152/8153/8156
```
本机 `r8152` 是 **v1.12.13**：**认 RTL8156（2.5G），不认 RTL8157（5G）**。
5G 网卡需要 r8152 v2.17+ 或内核 6.x —— 插上本机会不识别或退化成 `cdc_ether` 跑不出速度。

**两个配套约束：**
- **网线两端都要 2.5G 才有效。** 路由器/交换机还是千兆的话，单端换网卡等于没换。绕开办法：一根网线把两台机器**直连**，两端各一个 2.5G 网卡，点对点跑满。
- **别插在外接 Hub 上。** `lsusb -t` 看链路，若串着外接 Hub 就是共享带宽，网卡要插**主板直出的 Type-A 口**。

## 传输耗时参考（传大文件/大模型）

传一个 8 GB 模型：千兆 69 s / USB 3.0 20 s / 万兆 7 s。
**偶尔传一次的话这几十秒不值得折腾，日常调试和推理的瓶颈在内存带宽和 8GB 容量上，不在网口。
⚠️ **但本机内存带宽实测不是标称的 102.4 GB/s** —— EMC 实际锁在 2133 MHz（68 GB/s），见 `references/bandwidth-verification.md`。**引用内存带宽前先核实际 EMC**，别把这个标称值当本机事实。**
