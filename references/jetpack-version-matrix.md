# JetPack / L4T Version Identification & Device Support Matrix (mid-2026)

## How to Check What's Installed (no SDK Manager needed)

```bash
cat /etc/nv_tegra_release          # R36 (release), REVISION: 4.7 → L4T 36.4.7
uname -a                           # 5.15.148-tegra → L4T 36.x family
dpkg -l | grep nvidia-l4t-core     # nvidia-l4t-core 36.4.7-... → exact L4T
cat /proc/device-tree/model        # "NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super"
```

Mapping: JetPack 5.x = L4T 35.x (kernel 5.10) · JetPack 6.x = L4T 36.x (kernel 5.15) · JetPack 7.x = L4T 38.x/39.x (kernel 6.8, Ubuntu 24.04).

## Device ↔ L4T Support Matrix (verified 2026-07 from developer.nvidia.com/embedded/jetson-linux-archive)

| L4T / JetPack | Released | T5000 | T4000 | AGX Orin | Orin NX | Orin Nano |
|---|---|---|---|---|---|---|
| 38.2 (JP 7.0) | Aug 2025 | ✔ | — | — | — | — |
| 38.4 (JP 7.1) | Jan 2026 | ✔ | ✔ | — | — | — |
| **39.2 (JP 7.2)** | **Jun 2026** | ✔ | ✔ | ✔ | ✔ | **✔** |
| 36.5.0 (JP 6.2+) | Feb 2026 | — | — | ✔ | ✔ | ✔ |
| 36.4.4 (JP 6.1) | Jun 2025 | — | — | ✔ | ✔ | ✔ |
| 36.4.3 (JP 6.0) | Jan 2025 | — | — | ✔ | ✔ | ✔ |

**⚠️ JetPack 7.2.1 release details (verified 2026-08-31 from NVIDIA official + Seeed 公众号):**
- Current release for Orin Nano Developer Kit = **7.2.1** (Jetson Linux R39.2.1, latest JetPack for the kit)
- **SD 卡镜像已取消**：NVIDIA 官方下载页明示 "Jetson Orin Nano 开发者套件已不再提供 SD 卡镜像"
- **新安装方式 = Jetson ISO**：下载 ISO → 写 U 盘（≥16GB USB3.0）→ 引导 → 安装到 **SSD**（7.2 起新方法；有教程称 SDK Manager 也刷不了，只能 ISO）
- 软件栈：Jetson Linux 39.2 / Ubuntu 24.04 / 内核 6.8 / **CUDA 13.2.1** / TensorRT 10.16.2
- 内存收益（Seeed 实测）：Orin Nano 8GB 开机占用 6.2 的 ~1.4GiB → 7.2 的 ~800MiB（省 ~600MiB）；AGX Orin 32G 跑 Qwen3.5-27B 工作内存 24.6GB → 14.7GB
- 支持 Yocto 定制镜像（量产精简）
- **升级代价（对本机）：重装 = 全环境重建**——yolo_env/lerobot_env/ctranslate2 CUDA 编译（12.6 版要针对 13.2 重编）/语音链路/hermes 配置全没，CUDA 版本变化大（12.6→13.2）。用户时间线（秋招/比赛）下不建议现在刷；真刷先备份 /home/orin

**Common misconception answered:** "JetPack 7 doesn't support Nano" is only true for **7.0/7.1** (Thor T5000/T4000 exclusive). **JetPack 7.2 (L4T 39.2) brings AGX Orin / Orin NX / Orin Nano back.** To re-verify at any time, curl the archive page and parse `<tr>` rows — it's a plain HTML table:

```bash
curl -sL --connect-timeout 8 --max-time 20 -H "User-Agent: Mozilla/5.0" \
  "https://developer.nvidia.com/embedded/jetson-linux-archive" -o /tmp/jl.html
python3 -c "
import re
html = open('/tmp/jl.html').read()
for r in re.findall(r'<tr[^>]*>(.*?)</tr>', html, re.S)[:12]:
    cells = [re.sub(r'<[^>]*>', '', c).replace('&nbsp;',' ').strip() for c in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', r, re.S)]
    print(' | '.join(cells)[:180])
"
```

## Upgrade Advice

- **Never major-upgrade JetPack right before a deadline.** 6.x → 7.2 = Ubuntu 22.04→24.04 + kernel 5.15→6.8; every local setup (llama.cpp CUDA build, SearXNG Docker, systemd services, Qwen vision) must be re-adapted. High flip risk.
- Known-good local config (2026-07): Orin Nano Super, **JetPack 6.2 / L4T 36.4.7**, MAXN_SUPER power mode, llama-server CUDA build with `GGML_CUDA_ENABLE_UNIFIED_MEMORY` compiled in.
- Old Jetson Nano (2019, Tegra X1): final supported release is **JetPack 4.6.4** — never flash 5.x+.
- L4T 36.4.7+ carries the NvMap security patch (CVE-2025-33177) — see main SKILL.md for the memory implications.
