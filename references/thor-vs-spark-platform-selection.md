# Jetson 平台选型：Thor vs DGX Spark，以及"算力高≠跑模型快"的带宽瓶颈

> 2026-08-14 用户问"对比 jetson thor 和 agx spark"、"thor 算力更高不是更适合跑本地推理模型吗"。注意：**"Jetson AGX Spark" 这个名字不存在**（NVIDIA 官方 404）；用户实际指 **DGX Spark**（桌面个人 AI 超算）。对比时先纠正命名再给数据。

## 官方规格对比（2026-08-14 抓自 nvidia.com，curl 可直连）

| | **Jetson AGX Thor** | **DGX Spark** | **本机 Orin Nano Super** |
|---|---|---|---|
| 定位 | 机器人/物理AI边缘平台 | 桌面个人AI超算 | 紧凑边缘 |
| 芯片 | Blackwell GPU（Thor） | GB10 Grace Blackwell 超级芯片 | Orin |
| AI 算力 | **2070 FP4 TOPS** | **1000 FP4 TOPS**（1 PFLOPS） | 67 TOPS INT8 sparse |
| 内存 | 128GB LPDDR5X 256-bit | 128GB 统一内存 | 8GB（~4GB carveout） |
| 带宽 | **273 GB/s** | **273 GB/s** | **102 GB/s** |
| CPU | 14核 Arm Neoverse-V3AE（锁步冗余） | 20核 Arm Grace | 6核 |
| 功耗 | 130W 整机 | TDP ~100W 级 | 7-25W |
| 存储/网络 | 千兆以太网（机器人用） | 4TB NVMe + 10GbE + ConnectX-7 | microSD/NVMe |
| 形态 | 模块/载板，嵌入机器人 | 150×150×50.5mm 桌面盒 1.2kg | 开发套件 |
| 价格 | 开发者套件 **$3499** | ~$3999 | ~$249 |
| 软件 | JetPack 7.x (L4T 39.x) | DGX OS / 桌面 Linux | JetPack 6.2 (L4T 36.4.7) |

## 核心洞察：LLM 生成瓶颈是内存带宽，不是 TOPS

**用户常见误区**："Thor 算力更高（2070 vs 1000）不是更适合跑本地推理模型吗？"

**答案：单用户单请求的 token 生成速度 ≈ 内存带宽 ÷ 模型大小，与 TOPS 无关。**

```
27B Q4 模型 ≈ 15GB 权重
理论生成速度 = 273 GB/s ÷ 15GB ≈ 18 tok/s
```

Thor 和 Spark 带宽**都是 273 GB/s** → 跑同一个模型生成速度完全一样。2070 vs 1000 TOPS 在这个场景体现不出来——带宽是同一个水管，算力再高水也流不快。

**TOPS 什么时候才重要：**
| 场景 | 瓶颈 | Thor vs Spark |
|---|---|---|
| 生成 token（聊天/续写） | 带宽 | 打平（都 273 GB/s） |
| prefill 处理长输入 | 算力 | Thor 快 ~2 倍 |
| 多路视觉并行（多相机 VLA） | 算力 | Thor 碾压 |
| 同时跑视觉+语言+控制 | 算力 | Thor 碾压 |

机器人要的是后三行 → Thor 的 2070 是给机器人（Figure/Atlas/Digit 都用它）准备的；聊天模型用不上。

**对本机的推论：** Orin Nano Super 带宽 102 GB/s → 27B Q4 理论 ~6.8 tok/s，而且 15GB 权重塞不进 8GB。这也是为什么本机 2B Q4（1.9GB）能跑 28-32 tok/s 而 27B 想都别想。

## Qwen3.6-27B 评估（2026-08-14 查证）

- 2026/4/22 阿里开源，27B **稠密**多模态（图像/视频/文本），架构 `Qwen3_5ForConditionalGeneration`，Apache-2.0
- 编程旗舰级：WE-bench Verified 77.2、SWE-bench Pro 53.5、Terminal-Bench 2.0 59.3、SkillsBench 48.2（全面超越前代开源旗舰 Qwen3.5-397B-A17B）；GPQA Diamond 87.8
- 部署：官方 FP8（ModelScope `Qwen/Qwen3.6-27B-FP8`）；GGUF 全量化档（`unsloth/Qwen3.6-27B-MTP-GGUF`，Q2~Q8，下载 120万/1293 likes）
- **本机跑不动**：Q4_K_M ≈ 16-17GB 超内存；IQ4_XS/Q3_K_M ≈ 13-14GB 勉强但系统+llama.cpp 开销后很悬；就算塞进去 27B dense 在 Orin 上 2-4 tok/s，比 2B 慢一个数量级
- 想要"比 2B 强又能本地跑"→ 看 MoE 结构（如 Qwen3.6-35B-A3B），激活参数少，边缘可行

## 资料抓取技巧（无代理环境）

- **`web_extract` 这台机器没接线**（SearXNG search-only）→ 抓页面用 `curl -A "Mozilla/5.0..."` 直连
- **ModelScope API 可直连**（JSON）：`curl -s "https://modelscope.cn/api/v1/models/Qwen/Qwen3.6-27B-FP8"` → 名称/架构/许可证/下载量
- **hf-mirror API 可直连**（HF 主站超时）：`curl -s "https://hf-mirror.com/api/models?search=Qwen3.6-27B-GGUF&limit=5"` → 找 GGUF 量化版
- NVIDIA 官方页：`nvidia.com/en-us/autonomous-machines/embedded-systems/`（含全系规格表）可 curl；`jetson-agx-thor-developer-kit` 子页 404，用主列表页
- 新闻/评测正文：SegmentFault（segmentfault.com/a/...）curl 后可去标签提取正文
