---
name: jetson-orin-inference
description: 'Use when 问 Jetson Orin 推理：模型能不能跑、多少 tok/s、为什么这么慢、性能拉满没有、该选哪档量化、带宽/EMC 到顶没有。Covers model selection, Ollama/llama.cpp setup, context & memory ceilings, speed/bandwidth bottleneck diagnosis.'
---

# Jetson Orin LLM Inference

## When to Use
- Setting up or troubleshooting local LLM inference on Jetson Orin hardware
- ⚠️ **速度/带宽类问题【先读完参考再动机器】**：「怎么这么慢」「性能拉满了吗」「带宽到不了 100G」「是不是没调对」「该换哪档量化」
  → 动手前先读完 `references/decode-throughput-limits.md`（判瓶颈三步表 + CPU/GPU 对撞实验 + **已证无效的参数清单** + 官方对标表 + 大词表隐形税）
  与 `references/bandwidth-verification.md`（**带载采样**、三个独立读数）。
  **这些实验在本机已经做过并落了数字**，重跑一遍等于把已知答案再测一次：用户会直接问「你不是记录过吗」。
  唯一还没入库的是**锁频后的基线** —— 真要测就先 `sudo nvpmodel -m 2 && sudo jetson_clocks`，
  否则 EMC 可能停在 2133，绝对值低 8–9%，测出来的数比库里记的还低、又得来一轮复核。
- **用户说「我之前上传的 skill」/「记录推理速度的那个 skill」** → 本地就是本技能；
  GitHub 公开镜像是 `zazuss/jetson-orin-tuning`（public，仅 6.7KB SKILL.md + 5 个 references，**比本地旧一个多月、缺 20 个 reference**），
  另有 `zazuss/mlc-llm-on-jetson`、`zazuss/llama-prism-on-jetson` 两个专项归档。
  用户报「我记得跑到过 50」这类历史数字时，先在这三个里查，别重测。
  （50 t/s 那个数确实存在：MLC + Qwen3-1.7B q4f16_1 = 53.7 t/s，但只在 16 字 prompt 的空载分，同二进制 8K 只剩 15 —— 详见 `references/mlc-llm-context-limits.md`）
- **问「llama.cpp 要不要更新 / 本机构建落后多少」** → see `references/llamacpp-build-and-upgrade.md`
  （本机 semver 与上游 tag 对齐，别拿 dev build 号和 tag 比；只为新模型家族/音频能力升，
  别为别家后端的 kernel 优化升；升级成本在重测 llama-server 参数）
- **问「换用别的硬件部署 X 模型好用吗」/「单说 X 模型性能怎么样」/ 要按参数量估显存与速度** → see `references/model-sizing-moe-vs-dense.md`
  （含**专家分层 offload 的实测速度**：分水岭是「内存装不装得下全部专家」而不是显卡快不快；
  **按内存定档（RAM ≥ 专家 + 10 GB）再谈显卡**、32 GB 档的模糊带、查表文件另计、`--kv` 各档位代价；
  「8G 显存跑千亿」的 8G 是独显显存，统一内存设备结构上不成立；
  **aarch64 产物存在 ≠ Jetson 能跑**，先核官方支持列表；取各量化档体积用 `/api/models/<repo>/tree/main`，
  `siblings` 端点没有 size 字段会全读成 0.00 GB）
  （**第一件事是核型号真名存不存在** —— 用户报的型号常缺一档或错一代，按官方组织枚举仓库再答，
  顺着错前提往下算整段都废；显存按**总参数**、速度按**激活参数**，MoE 与稠密在这两栏结论可以完全相反；
  KV 只数 `full_attention_interval` 决定的全注意力层，别用总层数；显存不够时 `-cmoe`/`-ncmoe` 把专家挪到内存，
  稠密模型没有这条退路）
- **问「`-ctk/-ctv` 该选哪一挡」/「FP8 KV 值不值」/「KV 量化掉多少速度」** → see `references/long-context-memory-budget.md`
  （sm_87 上 `f8_e4m3` 被 `q8_0` 支配：少 6% 显存、深处 decode 慢 27%；四挡在短上下文速度相同，
  差别只在 d≥16K 放大；量化 KV 在深处会拖慢 decode，与「decode 不随 `-c` 退化」是两条轴）
- **问「能开多大上下文」/「256K 为什么内存满」/「能供模型用多少内存」/ 要按 token 数估内存** → see `references/long-context-memory-budget.md`
  （分配上限不是常数：单次连续 ≈ `MemAvailable` − 200 MB，分块累积按 768 MB 整块跳变（4 608→5 376），
  引用时必须带上当时 available；磁盘重跑才可信，别背数字）
  （别用朴素 KV 公式：混合注意力只 8/32 层吃完整 KV、`q4_0` 实际只压 3.5x。改 `-c` 跑 8K/64K/128K/256K
  差 VmRSS 得斜率，实测 **~10.7 KB/token**；`-np` 默认 4 是**每个 slot 预留完整 n_ctx**，比 KV 量化更致命；
  8 GB 上 128K 是能干活的上限，256K 只剩 39–210 MB；**prefill 峰值**才是 OOM 真凶，不是稳态）
- **要用 Bonsai 9B 做本地 agent / 测它的智力与工具调用 / 问它能不能替云端模型** → see `references/bonsai-agent-capability.md`
  （现成探针 `scripts/probe-agent-capability.py`：十项分关，工具四格 + 闭环四格 + 分析两格，换模型也能跑；
  **问「能不能让它改文档 / 改代码注释」→ 再跑 `scripts/probe-doc-editing.py`**，七格判规则 8：
  能交但必须你定改哪处、格式要给样例，且它服从破坏性指令、尾零会丢）
  （`Ternary-Bonsai-2-9B-PTQ1_0.gguf` 是 **Qwen3.5** 架构；**必须 `enable_thinking:false`** —— 开着 60.9 s / 2192 token，
  关掉 9.4 s / 332 token，答案质量无差；`max_tokens` 小而 `content` 空 = thinking 把 token 烧完了，不是答不出；
  thinking 关后智力 5/5、10 个工具同场时调用 **10/10**（相似工具不选错、嵌套数组、枚举推断、危险操作反问、
  `RATE_LIMITED` 不重试不编造）、延迟 0.4–3.7 s。**但幻觉是分层的**：虚构书名/函数挡得住，
  虚构英文论文会编出作者年份章节 —— 论文/标准号/数据这类可引用事实必须外部核验。
  接 agent 前先看上下文：Hermes 真实 prompt 21–30K token，`-c 8192` 只够跑单题，接 agent 要 32K 起）
- **问「XX 模型能不能在这块板子上跑」/ 27B 放得下吗** → 先算权重体积再谈 t/s：8 GB Orin 的内存天花板有**两种测法，别混用**——单次 `cudaMalloc` **4.4–4.6 GB**（跟着当时 free 浮动，不存在固定值），分块累积 **5.25 GB**（7×768 MB，第 8 块失败）。llama.cpp 逐 tensor 分块分配，所以真实天花板是 **5.25 GB**，比单次值多 800 MB。27B-PTQ1_0 权重 5671 MB 差 **295 MB**：看起来只差一点，但关掉整个图形栈也只省 250 MB，再加 KV cache 就永远没有安全余量、随时被 OOM kill → 实际不可行（`-ngl` 部分卸载能起但掉到 3 t/s，不值得）。**8 GB 这档上限就是 9B**，27B 要 32/64 GB 板子。测的时候必须前台跑，`background=true` 会把进程塞进 memory.max≈3.65 GiB 的 worker cgroup，测出的上限是被截断的假数字
  量化档位也别默认拿最小的：`PTQ1_0` 是最省内存也最差的一档，要质量用 `PQ2_0`（见同一 reference 的档位表）
  体积别手写探针量，跑 `scripts/cuda-malloc-ceiling.cu`（二分单次上限 + 分块累积 + 直接对照目标权重）；
  转速度用带宽外推 `t/s × 权重MB / 1024 = 有效带宽`（9B 锚点 67.8 GB/s，占 98 GB/s 峰值的 69%），
  目标尺寸的 `t/s ≈ 67.8 × 1024 / 权重MB`，prefill 按参数量线性缩 —— 解码是带宽受限，堆参数只换智商不换速度
- **要跑 MLC-LLM / 问 MLC 上下文多少 / 32K 被拒 / MLC 能不能量化 KV** → see `references/mlc-llm-context-limits.md`（**三个**隐藏 8192 限制：必须显式传 `model_lib=`、`EngineConfig(max_total_sequence_length=)` 两个字段、以及 `gpu_memory_utilization` 默认 0.85 预分配直接 OOM 要压到 0.5 + `max_num_sequence=1`；`--overrides context_window_size` 只改 model_lib 不改运行时；MLC **没有 KV 量化**，KV 固定 0.11 MB/token fp16，只有 `sliding_window_size` 能省内存；jetson-ai-lab wheel 只有 jp6 通道，JP7 必须自编；**报 decode t/s 必须同时报上下文长度和 prompt token 数**（16 字 prompt 测出的 53.7 是空载分，8K 只剩 15）；32K 实测 OOM；OOM 别追 NvMap/CMA，判瓶颈用 tegrastats 的 GR3D vs EMC；**跨来源比 tok/s 前先核 `vocab_size`**（同为 1.7B，Qwen3 词表 151936 vs SmolLM2 49152，lm_head 占 18% vs 6%，实测差 17%）；**MLC 只当「可行性尺子」，不做生产后端** —— NVIDIA 已把 MLC benchmark 页归档，新站 Models 页 0 次提 MLC、推的是 llama.cpp）
- Choosing the right model size/quantization for 8GB RAM hardware
- Configuring Ollama for Jetson Orin GPU inference
- Downloading large GGUF files from HF mirror (GFW environment)
- **要给 llama.cpp 编 CUDA / 官方 release 只有 CPU 包 / 模型报 unknown type（三元 PTQ1_0、PQ2_0 这类私有量化）** → see `references/llama-cpp-cuda-build.md`（cmake 参数与 sm_87、成功标志是 libggml-cuda.so 不是 llama-cli、**不加 `-st` 会进交互假装卡死**、**不钉 `-c` 则按模型原生上限（本例 262144）分配 KV 而 OOM**、输出别接 `| tail`、实测 9B 三元 36.8 t/s、**上下文 128→65536 生成只掉 1.3%、KV 要按全注意力层数算不能按 block_count**）
- Questions about which JetPack/L4T version to flash, or whether a JetPack version supports this board → see `references/jetpack-version-matrix.md` (device↔L4T matrix, local version check commands, upgrade advice)
- **本机 I/O 速度与扩展余量**（网口是千兆还是万兆、哪个接口最快、能不能加万兆/USB 网卡、PCIe 还有没有槽、传大模型要多久）→ see `references/orin-nano-super-io-capability.md`（实测接口清单、虚拟接口 speed=10000 陷阱、PCIe 带宽换算、USB 网卡买前驱动自查）
- **内存带宽对不上标称 / 「实测为什么只有一半」/ Super 模式到底生效没有 / EMC 频率** → see `references/bandwidth-verification.md`（EMC 频率核查命令、EMC×2=LPDDR5 MT/s 换算表、**测 GPU 不测 CPU**、把"打对折"拆成 访问效率×频率比例、C/CUDA 探针源码要点、**软办法全部无效只能重刷 BCT**）
- **单流 tok/s 上不去 / 「是不是没调对」/ 「性能拉满了吗」/ 该选哪个量化档或多大模型 / 要不要上投机解码** → see `references/decode-throughput-limits.md`（先用 tegrastats 判瓶颈、**CPU-only 与 GPU 同权重对撞实验**（此尺寸两边生成速度相同 → 墙是统一内存带宽、GPU 只买回 prefill）、**「服务在应答 ≠ 在 GPU 上」的自噬循环**、K-quant 比 Q4_0 慢一倍的反例、**大词表 lm_head 是隐形税**、投机解码在算力饱和时必亏、原厂官方对标表；探针 `scripts/decode_probe.py` 一次出 tok/s + GPU/EMC 占用与判定）
- **「能不能再快点」/ 要把 3B 级模型从 10 t/s 抬到 40+ / 问投机解码、草稿模型、dflash / 问本地小模型能不能当 agent 核心** → see `references/speculative-decoding-dflash.md`（**dflash 是本机唯一赚的投机路线，实测 4.1×**：完整启动命令、三个有效旋钮（`--reasoning-budget 0` +22%、`--spec-draft-p-min 0.20` +8%、主模型换 Q4_K_S +12%）、已证无效参数清单、cgroup OOM 与 `ulimit -l` 陷阱、**内容类型×速度对照表**（JSON 71.9 / 数学 70.3 / 代码 39.4 / 闲聊 19.6）、agent 能力实测判据）
  关键结论：`draft-simple`（通用小模型当草稿）在算力饱和设备上必亏，`draft-dflash`（吃目标模型中间层特征）才能赚；**报速度必须带场景类型与 thinking 开关状态**。
- **能不能给 Orin 换更大内存 / 焊颗粒扩容 / 有没有人成功过 / 板子上有没有预留焊盘** → see `references/orin-module-memory-expansion.md`（SKU 天花板表、**LPDDR 无 SPD + 签名 SKU 锁 = 换颗粒必然不认**、社区零案例及“Jetson 扩容”其实是扩存储、行业反证、软件层真正能做的扩容、想练 BGA 就换靶子）
- Questions about YOLO/CV inference FPS on this box → see `references/yolo-benchmark-orin-nano-super.md` (frame-rate estimates, the "官方 240 FPS" 出处 = AGX Orin 32GB not Nano Super, LLM-vs-YOLO bottleneck comparison, competition recommendation)
- Setting up YOLO/CV env on JetPack 6.2 (venv, numpy/opencv pitfalls, TensorRT apt packages) → see `references/jetson-cv-yolo-env-setup.md`
- **Deploying YOLO to TensorRT WITHOUT CUDA torch** (ultralytics engine export/predict both require CUDA torch; hand-written TRT script is the working path) → see `references/jetson-cv-yolo-env-setup.md` §"TensorRT engine" + ready-to-run `templates/yolo_trt.py` (cuda-python 12.9.7, device-pointer buffers, 22.7 FPS verified)
- **对比 Jetson 平台选型 / 判断新大模型能否本地跑**（Thor vs DGX Spark、Qwen3.6-27B 这类新模型、以及"算力高≠跑模型快"的带宽瓶颈问题）→ see `references/thor-vs-spark-platform-selection.md`（官方规格对比、LLM 生成受带宽限制的推理、Qwen3.6-27B 评估、ModelScope/hf-mirror API 抓资料技巧）。注意：**"Jetson AGX Spark" 不存在，用户实际指 DGX Spark**
- **买非 Jetson 设备跑 27B 级模型 / 统一内存 vs 独显借内存 / 存内计算(CIM)芯片现状**（Mac Mini M4 24GB 选型、PCIe 带宽瓶颈、eGPU 可行性、MemryX MX3/IBM NorthPole 为什么跑不了 LLM）→ see `references/edge-device-27b-selection.md`
- **Jetson Orin Nano 2（2026-08-25 发布）/ LLM 硬件选型原则**（78 TOPS/120GB/s/$199、带宽>TOPS、上下文=容量、TPU/NPU 不适合 LLM、MoE 内存陷阱、低功耗统一内存设备对比）→ see `references/orin-nano2-llm-hardware-selection.md`
- **部署 Open WebUI 网页聊天界面（Week 3 训练营任务）**：容器启动慢/UFW 拦容器→宿主/Ollama 只监听 127.0.0.1/WEBUI_AUTH 不豁免 API/模型列表空要注册用户/CMA 耗尽用 OLLAMA_NUM_GPU=0 CPU 模式 → see `references/open-webui-ollama-deploy.md`（含最终可用启动命令、测试命令、踩坑链 10 条）
- **不想自己编译 llama.cpp / 要一个开箱带 CUDA 的 arm64 预编译**（Hermes 0.22+ 的 `llamacpp-cuda` 包）→ 见 §现成 llama.cpp CUDA 预编译（Hermes pm 包）
- **测「能跑多快」/「算力怎么这么低」/ 判瓶颈是带宽还是算力 / 50 tok/s 能不能到** → see `references/llm-benchmark-roofline.md`（锁频前提、llama-bench 分报 pp/tg、roofline 换算脚本、本机基准点、答「算力低」的四步框架）
- **本地 embedding / 语义检索（bge-m3 + ollama，给记事本/记忆/技能做向量检索）**：拉模型被 GFW 挡（Cloudflare R2 DNS 超时，卡在最后一小块）要挂代理重启 daemon；`cudaMalloc failed` 是内存争抢不是 Jetson iGPU 不支持（`ollama ps` 看 PROCESSOR 确认）；GPU 比 CPU 快 4.6×；切块必须处理 `§` 分隔符否则整份记忆变一个块 → see `references/ollama-embeddings-local-search.md`

## 现成 llama.cpp CUDA 预编译（Hermes pm 包，2026-10-16 实测）

**不必再自己编**：Hermes v0.22+ 的包管理器带 `llamacpp-cuda`，装的是 **官方预编译 `linux-arm64` + CUDA 版**（自带 cudart/cublas，不依赖系统 CUDA toolkit）。

```bash
hermes pm install llamacpp-cuda          # 后台跑，GitHub 会 read timeout 重试，约 10-30 分钟
# 落地目录 ~/.hermes/tools/llamacpp-cuda-<build>-linux-arm64/
```

实测（本机 Orin Nano Super 8GB / L4T r39.2.1）：
```bash
D=~/.hermes/tools/llamacpp-cuda-11370-linux-arm64
cd $D && LD_LIBRARY_PATH=$D ./llama-cli --list-devices
# Available devices:
#   CUDA0: Orin (7485 MiB, 5762 MiB free)      ← 直接认出 Jetson iGPU，无需 nvcc
cd $D && LD_LIBRARY_PATH=$D ./llama-cli --version
# version: 0.5.0-dev (build 11370, commit bed0a8566)
```

要点/坑：
- **必须 `LD_LIBRARY_PATH=$D`**（或 `cd` 进去跑）：二进制是 15K stub，`.so` 和 `libcublas*`（646 MB 的 `libcublasLt.so.13`）都放在同目录，不设就找不到库。经 Hermes bootstrap/pm 环境启动时 PATH 会自动带上。
- 自带 `libcudart.so.13` / `libcublas.so.13` / `libcublasLt.so.13` = **CUDA 13 运行时**，与系统 L4T 的 CUDA 版本无关，也不需要 `/usr/local/cuda`。
- 含 `ggml-rpc-server`（可跨机 RPC 拼算力）。
- 上面"PrismML 不为 arm64 提供 CUDA"只针对 **PrismML/Bonsai 的预编译产物**；llama.cpp 上游官方 arm64 预编译**是有 CUDA 的**，别把两者混为一谈。
- 用这个跑模型时，模型选型/内存坑（NvMap、CmaFree、KV 量化、`--fit off`、`--no-mmproj-offload`）与本文其余章节完全一致 —— 换二进制不换规矩。

## Hardware Context
- **Jetson Orin Nano Super**: 8GB shared RAM (LPDDR5), ~4GB GPU carveout (~3.5GB CUDA usable), **102 GB/s bandwidth (user: 105 GB/s — never quote 51.2 GB/s for the Super)**
- **I/O：网口是【千兆】不是万兆**（Realtek RTL8111/8168 Gigabit，驱动 `r8168`，接口 `enP8p1s0`）。**万兆是 AGX Orin 载板的规格**，Nano 这一档没有。对外接口最快的 = USB 3.2 Gen 2（4×Type-A，10 Gbps）；整体最快 = M.2 NVMe（PCIe Gen3 x4，实测裸设备 1.7 GB/s）。⚠️ **判物理网口能力别用 `cat /sys/class/net/*/speed` —— `docker0`/`veth*`/`br-*` 会报 `10000`（内核给虚拟接口的默认值），会把千兆板子误判成万兆**；看 `lspci -nn | grep -i ethernet` 的芯片型号。判 USB 代数看 `/sys/bus/usb/devices/*/version`（`3.10` = USB 3.2 Gen 2，**不是 USB 3.0**）不看名字。想上万兆要加 USB 网卡时，**买前先 `modinfo r8152` 查芯片 alias**（本机 v1.12.13 认 RTL8156/2.5G，不认 RTL8157/5G）。完整实测与命令见 `references/orin-nano-super-io-capability.md`
- **Orin NX bandwidth ≈ Nano Super (2026-08-20, NVIDIA 官网实测)**：NX 8/16GB = 102.4 GB/s，Nano Super = 102 GB/s——两者都是 128-bit LPDDR5，**带宽基本一样（差 0.4 GB/s）**。Nano Super 就是 NVIDIA 把 Nano 内存频率拉到 NX 水平的产品。**换 NX 带宽无升级价值**；NX 的真实差距是算力（100 vs 67 TOPS，+33%），LLM 大概快 20-30%；要带宽翻倍只能上 AGX（204.8 GB/s）。用户测的 19 tok/s 瓶颈是 GPU 算力（INT4 反量化+矩阵）不是带宽——别建议"换 NX 提速"
- **Compute: 67 TOPS INT8 sparse = ~33 TOPS INT8 dense（2026-08-22 确认口径）.** NVIDIA 标称全是稀疏值（Ampere 2:4 结构化稀疏，营销数字）；稠密砍半：**INT8 dense ≈ 33 TOPS，FP16 dense ≈ 16-17 TOPS**（Tensor Core FP16 = INT8 一半），FP32 ≈ 2 TFLOPS。实际意义：跑 LLM 吃 FP16 量级（~16 TOPS，对应 Qwen 2B 19-28 tok/s），YOLO/TensorRT INT8 才能吃满 ~33 TOPS（对应 22.7 FPS 实测）。对比别家芯片必须用稠密口径——瑞萨 RZ/V2H 标 8 dense/80 sparse，Orin 稠密是它 4 倍，别看纸面 67 vs 80。Never quote 40 TOPS for this box.
- 1024 CUDA cores @ 1.0 GHz, UMA architecture
- Power mode: `MAXN_SUPER` (`nvpmodel -m 2` + `jetson_clocks`)

## Environment Setup

### Required Environment Variables
Add to `/etc/systemd/system/ollama.service.d/override.conf`:

```ini
[Service]
Environment="GGML_CUDA_ENABLE_UNIFIED_MEMORY=1"
Environment="GGML_CUDA_FORCE_MMQ=1"
Environment="GGML_CUDA_MMV_Y=1"
```

Then reload + restart:
```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

**IMPORTANT: `GGML_CUDA_ENABLE_UNIFIED_MEMORY` is a COMPILE-TIME flag.** Setting the env var at runtime has NO effect unless the flag was enabled during build:

```bash
cmake .. -DGGML_CUDA=ON -DGGML_CUDA_ENABLE_UNIFIED_MEMORY=ON -DCMAKE_BUILD_TYPE=Release
```

Check if properly compiled in: `strings /path/to/llama-server | grep -i "unified_memory"` — should return a match. If no match, the `.cu` files were not recompiled with the flag.

**Forcing a rebuild when cmake shows `UNINITIALIZED=ON`:** The CMakeCache.txt may show `GGML_CUDA_ENABLE_UNIFIED_MEMORY:UNINITIALIZED=ON` after running `cmake ..`. This means the flag was configured but the CUDA source files were NOT recompiled (build system cached them as up-to-date). Force rebuild:
```bash
find . -name "*.o" -path "*ggml-cuda*" -delete  # delete object files
cmake --build . --target ggml-cuda -j4            # triggers actual CUDA recompilation
```

On Jetson Orin, CUDA compilation of `ggml-cuda` can take **3-5 minutes** even with `-j4`. Don't time out — use `background=true` with a 600s timeout or poll the build.

| Env Var | Why |
|---|---|
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` | Lets model weights exceed 4GB GPU carveout using system RAM (must be compiled in — see above) |
| `GGML_CUDA_FORCE_MMQ=1` | Reduces compute buffer — **required for mistral3 arch**, optional for qwen2 |
| `GGML_CUDA_MMV_Y=1` | Optimizes matrix-vector multiply kernels |

## Model Selection Guide (Jetson Orin Nano Super 8GB)

### Speed-Expectation Table
See `references/benchmarks.md` for full data.

| Model | Quant | Size | Max Ctx | Speed | Quality |
|---|---|---|---|---|---|
| **Qwen3.5-2B** 🏆 | Q4_K_M | 1.9 GB | **32K vision / 64K text** | **~29 tok/s** (25W mode) / ~19.5 tok/s (15W) | Best speed — vision-capable (unsloth mmproj). **64K context only works for text; vision requires 32K** due to NvMap quota (~3.5GB on Orin). **Speed is determined by power mode** — 25W (ID 1) gives GPU 918MHz + EMC 3.2GHz vs 15W's 612MHz + 2.1GHz. Flash attention improves prompt processing from 145→192 tok/s. Batch size 64 (not 256) is optimal for single-user inference. |
| **Ministral 3B** 🏆 | Q4_K_M | 2.0 GB | **32K** | **26.5 tok/s** | Best 3B — **verified agent model** (tool calling works, see §Ministral 3B as Agent Model) |
| **Qwen3.5-4B** | IQ4_NL | 2.40 GB | **64K** | **19 tok/s** (`-ngl 99`, vision service stopped) / 11 tok/s (`-ngl 20`) | **Best 4B** — agent-capable, tool calling verified (BFCL-style OpenAI tools → `get_weather`/`set_light` format-perfect) |
| Phi-4-mini 3.8B | Q3_K_M | 2.12 GB | ~32K | ~14 tok/s | Good 4B alt |
| Qwen3.5-35B-A3B | IQ1_M | 9.4 GB | — | ❌ Too big for 8GB | — |

### Key Insights
- 4B models max ~19-20 tok/s on 102 GB/s bandwidth (compute-bound, not bandwidth-bound — theoretical bandwidth limit for 2.4GB is ~43 tok/s but GPU INT4 kernels cap well below)
- 3B models hit ~18-20 tok/s — the **sweet spot** for quality vs speed
- 2B models fast (~28 tok/s) — Qwen3.5-2B is also vision-capable via unsloth mmproj；**已下过纯文本 `Qwen3.5-2B-Q4_K_M.gguf` 的话不必重下权重**，补一个视觉投影即可配对：`bjivanovich/Qwen3.5-2B-Vision-GGUF` 的 `Qwen3.5-2B.BF16-mmproj.gguf`（671 MB），实测与本地 Q4_K_M 主权重直接兼容，服务 `modalities` 报 `vision:true`
- **Compute buffer differs per architecture**: `mistral3` requires ~30 KB/ctx vs `qwen2` ~15 KB/ctx → mistral3 max context is lower
- `GGML_CUDA_FORCE_MMQ=1` dramatically reduces compute buffer (required for mistral3 at 32K+)

### Ollama Modelfile Template
```ollama
FROM /home/orin/models/model-name.gguf

TEMPLATE """{{- if .System }}<|system|>{{ .System }}{{- end }}
<|user|>{{ .Prompt }}<|end|>
<|assistant|>{{ .Response }}<|end|>"""

PARAMETER num_ctx 32768
PARAMETER num_batch 128
PARAMETER temperature 0.1
PARAMETER num_gpu 99
```

### Finding Max Context
Test incrementally — compute buffer scales linearly with context:
```bash
# Compute buffer at N ctx ≈ N × 30.7 KB (mistral3) or N × 15 KB (qwen2)
# OOM if total (buffer + KV cache + weights) > 3.5 GB CUDA device memory
```

## Downloading Models (HF Mirror / GFW with SSL workaround)

### GFW 下先探连通性，ModelScope 通常比 hf-mirror 更可用

```bash
curl -s -o /dev/null -w 'hf=%{http_code} ' --max-time 8 https://huggingface.co
curl -s -o /dev/null -w 'ms=%{http_code} ' --max-time 8 https://modelscope.cn
curl -s -o /dev/null -w 'gh=%{http_code}\n' --max-time 8 https://github.com
```
本机常见结果 `hf=000 ms=302 gh=200`（huggingface 全断）。此时直接用 ModelScope，不必先试 hf-mirror：

```bash
# 仓库是否存在 / 下载量 / 文件列表（Recursive 才列子目录）
curl -sL "https://modelscope.cn/api/v1/models/unsloth/Qwen3.5-2B-GGUF"
curl -sL "https://modelscope.cn/api/v1/models/unsloth/Qwen3.5-2B-GGUF/repo/files?Recursive=true"

# 直链：注意是 resolve/master/，不是 HF 的 resolve/main/
https://modelscope.cn/models/<org>/<repo>/resolve/master/<file>.gguf
```

- **≥1 GB 的 gguf 一律用 `terminal(background=true, notify=true)` 下。** 前台 `nohup curl ... &` 会随前台超时被杀（exit -1），文件停在半截看起来像“下载完了”；后台任务完成时会带 `ls -la` 回执，用它核字节数才算完成。
- 查“有没有更小的型号”时逐个探 API，不要凭记忆报型号：本机探测结果 Qwen3.5 最小档就是 **2B**（0.6B/1B/1.7B 均 404，只有 4B 往上）—— 所以「靠换更小模型冲更高 t/s」在 Qwen3.5 这条线上没有路。

**Query model availability BEFORE downloading — hf-mirror API works where huggingface.co API doesn't** (2026-08-18 verified):
```bash
# List all models from an org (e.g. prism-ml Bonsai family):
curl -sL --connect-timeout 10 --max-time 25 "https://hf-mirror.com/api/models?author=prism-ml&limit=30"
# List files in a specific repo:
curl -sL "https://hf-mirror.com/api/models/prism-ml/Ternary-Bonsai-8B-gguf"
# Read a repo README raw:
curl -sL "https://hf-mirror.com/prism-ml/Ternary-Bonsai-8B-gguf/raw/main/README.md"
```
huggingface.co API direct fails from this box (GFW); hf-mirror.com API returns full JSON (download counts, sibling filenames, tags). READMEs often carry size tables + benchmark tables (e.g. Bonsai 8B README has BFCL/IFEval vs base) — read before downloading to pick the right quant. Note: HEAD requests to hf-mirror file URLs return nothing (no Content-Length) — use README tables for sizes instead.

`curl` + hf-mirror.com is <1KB/s for large files. Use multi-connection tools. However, **aria2c can fail with SSL/TLS handshake errors** on Jetson Orin (older TLS library vs xethub CDN).

**Recommended tool order** (try in sequence):
1. `curl -k -L -C -` — most reliable, handles SSL redirects
2. `wget --no-check-certificate -c` — fallback  
3. `aria2c -x 4 -s 4` — only after curl/wget fail

```bash
# Option A: curl (preferred)
curl -k -L -C - -o model-name.gguf \
  "https://hf-mirror.com/org/model/resolve/main/model-file.gguf?download=true"

# Option B: wget with --no-check-certificate
wget --no-check-certificate -c -O model-name.gguf \
  "https://hf-mirror.com/org/model/resolve/main/model-file.gguf?download=true"

# Option C: aria2c (multi-connection)
aria2c -x 4 -s 4 --continue=true \
  -d ~/models -o "model-name.gguf" \
  "https://hf-mirror.com/org/model/resolve/main/model-file.gguf"
```

The `resolve/main` URL redirects to the xethub CDN — `curl -k` bypasses SSL verification and works where aria2c's SSL handshake fails.

### NvMap Security Patch & CUDA Memory Limits (L4T 36.4.7+)

### Real-World Memory Budget: Qwen3.5-2B Vision at 64K vs 32K

This session confirmed the practical NvMap limit on Orin Nano Super:

| Component | Size | 64K Context | 32K Context |
|:---|---:|---:|---:|
| Model (Q4_K_M) | 1.9 GB | 1.9 GB | 1.9 GB |
| KV cache (q4_0) | per-token | **1.79 GB** | **0.90 GB** |
| mmproj (F16) | 0.33 GB | 0.33 GB | 0.33 GB |
| Compute buffer | ~0.07 GB | 0.07 GB | 0.07 GB |
| **Total** | | **~4.09 GB ❌** | **~3.20 GB ✅** |

At 64K, total GPU allocations exceed the NvMap quota (~3.5 GB), causing `cudaMalloc failed: out of memory` on the compute buffer (the last allocation). At 32K, everything fits comfortably with ~300 MB headroom. Text-only at 64K works because without mmproj the total is ~3.76 GB — borderline but passes.

**Update (2026-06-26):** 64K vision IS achievable with llama-server (not Ollama) using `--fit off` + `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`. The `--fit off` flag skips the automatic memory fitting that fragments the NvMap carveout, allowing the mmproj (637MB cudaMalloc) to allocate before the fitting step grabs space. See **Workaround: `--fit off` for Vision at 64K** below.

**Bottom line**: For vision models on Orin, use 32K context unless you want text-only at 64K. If you MUST have 64K vision, switch from Ollama to llama-server and use the workaround above.

### Root Cause: CVE-2025-33177

NVIDIA's L4T 36.4.7 security release added NvMap allocation tracking that rejects `cudaMalloc` (and partially `cuMemCreate`) once cumulative allocation pressure approaches a safety budget — even when free physical memory is sufficient.

**Symptoms:**
```
NvMapMemAllocInternalTagged: 1075072515 error 12
NvMapMemHandleAlloc: error 0
cudaMalloc failed: out of memory
```
Even with 5+ GB free, allocations >~768 MB cumulative or handles >~195 are blocked.

**What's affected:**
- `cudaMalloc` for large allocations (>256 MB) fails after ~768 MB cumulative lifetime
- `cuMemCreate` (VMM API) works for up to 2 GB single-shot allocations. The apparent failure in llama-server was due to the VMM code not being wired into the weight-tensor allocation path, not the API itself being blocked (see VMM-Backed Allocator section below for the fix).
- Small allocations (≤256 MB) via VMM path work fine
- The limit is **cumulative** — freeing memory does NOT reset the counter. **Exception:** `sudo modprobe -r nvgpu && sudo modprobe nvgpu` fully resets NvMap state.

### 定位补丁位置（2026-08-19 实测诊断流程）

用户问"怎么去掉这个安全补丁"时，先确认补丁在哪一层再谈方案。实测命令链：

```bash
# 1. 确认 nvmap 是内核模块（不是用户态库）
lsmod | grep nvmap          # → nvmap 208896 193 nvgpu（nvgpu 依赖它）
modinfo nvmap | head -5     # → /lib/modules/5.15.148-tegra/updates/drivers/video/tegra/nvmap/nvmap.ko

# 2. 检查模块有没有可调的预算参数（结论：没有）
sudo modinfo -p nvmap       # → 只有 nr_colors，无 budget/limit 参数
ls /sys/module/nvmap/parameters/   # → enable_page_pools, nr_colors, pool_size（都调不了分配预算）

# 3. 补丁在 nvmap.ko 的 carveout 分配路径（nm 查导出符号）
sudo nm /lib/modules/5.15.148-tegra/updates/drivers/video/tegra/nvmap/nvmap.ko | grep -E "^.* T nvmap"
# → nvmap_alloc_handle, nvmap_alloc_handle_from_va, nvmap_carveout_alloc 是分配入口
# error 12 (ENOMEM) 就是 nvgpu 调 nvmap_carveout_alloc 返回的

# 4. 确认不在用户态 CUDA 库（NvMapMemAlloc 是内核导出函数，不是 libcuda 里的）
strings /usr/lib/aarch64-linux-gnu/nvidia/libcuda.so.1.1 | grep -c "NvMap"   # → 0
```

**结论**：补丁编译进内核模块 `nvmap.ko` 的 carveout 记账逻辑，无运行时参数可调。去掉它只有三条路（均未实测验证，谨慎）：
1. 换旧版 nvmap.ko（需同内核版本 5.15.148-tegra，会暴露 CVE-2025-33177 本地提权漏洞，5.5 分中危）
2. 改设备树扩大 CMA（`/proc/device-tree/reserved-memory/linux,cma` size=0x10000000 → 更大），但**扩池不一定绕过记账逻辑**，且 Orin 驱动耦合深易变砖
3. 绕行 VMM（`cuMemCreate` 路径不受补丁 gating，PyTorch `expandable_segments:True` 已验证，llama.cpp 需自行 patch）

**实用建议**：不要为跑大模型去动内核。KV cache 量化（`--cache-type-k q4_0 --cache-type-v q4_0`）+ 2B-4B 模型已经够用；真要跑 27B+ 用 Mac mini（Metal 无此限制）。

### Reset Technique (No Reboot)

Full NvMap state reset without rebooting:
```bash
# Stop ALL processes using the GPU first, then reload the kernel module
sudo modprobe -r nvgpu && sudo modprobe nvgpu
```

This works because `nvgpu` has no dependents preventing unload on Jetson. After reload, CUDA allocations work fresh. Long-running GPU processes (cosyvoice-server, etc.) accumulate handles over hours — restart them if large allocations start failing.

### CPU-Only Diagnosis: `CUDA_VISIBLE_DEVICES=""`

When a model fails to load with CUDA errors (NvMap, cudaMalloc OOM), use this to verify the model file is intact and llama.cpp supports the format:

```bash
CUDA_VISIBLE_DEVICES="" llama-server -m model.gguf -ngl 0 -c 2048 --no-warmup
```

This forces **pure CPU inference** — skips all CUDA initialization. Use when:
- NvMap `error 12` blocks CUDA loading — confirm model format is valid before debugging memory issues
- A custom/experimental quant format (e.g. Bonsai Q1_0) — verify llama.cpp loads it before tuning GPU params
- You suspect a CUDA build/linker issue vs a model problem

If the model loads on CPU but fails on GPU, the issue is memory/NvMap, not file corruption.

### VMM-Backed Allocator (`GGML_CUDA_VMM_BUFFERS=1`)

The `GGML_CUDA_VMM_BUFFERS=1` env var routes CUDA weight-buffer allocations through the CUDA VMM API (`cuMemCreate`/`cuMemMap`) instead of `cudaMalloc`. This was designed to bypass the NvMap security patch cap.

**Key finding (June 2026):** `cuMemCreate` works perfectly on L4T 36.4.7 — tested up to 2 GB single-shot allocation. The original failure was NOT due to cuMemCreate being blocked, but because the VMM code in llama.cpp only covered **compute buffers** (`ggml_backend_cuda_buffer_type_alloc_buffer`), NOT **weight tensors** (`ggml_backend_cuda_split_buffer_init_tensor` which uses raw `cudaMalloc`).

#### The Fix: Wire VMM into Weight Tensor Allocation

Modify `ggml/src/ggml-cuda/ggml-cuda.cu` in two places:

1. **`ggml_backend_cuda_split_buffer_context` (destructor, ~line 1035):** Add VMM tracking vector and free via `ggml_cuda_vmm_free_buffer` instead of `cudaFree` for VMM-allocated pointers.

2. **`ggml_backend_cuda_split_buffer_init_tensor` (~line 1099):** Before calling `ggml_cuda_device_malloc`, try `ggml_cuda_vmm_alloc_buffer` when `GGML_CUDA_VMM_BUFFERS=1` and the device supports VMM. On success, store the VMM buffer for cleanup; on failure, warn once and fall back to `cudaMalloc`.

See [references/vmm-split-buffer-patch.md](references/vmm-split-buffer-patch.md) for the exact patch and build instructions.

#### VMM Diagnostic Test

Run this standalone test to verify cuMemCreate works on the device before debugging llama.cpp:

```bash
export PATH=/usr/local/cuda/bin:$PATH
nvcc -o /tmp/vmm_test /tmp/vmm_test.cu -lcuda && /tmp/vmm_test
```

Test program: create a `.cu` file that calls `cuMemCreate` at various sizes (64 MB to 2 GB), verifies granularity, and also tests cudaMalloc for comparison. Expected output on L4T 36.4.7:
```
VMM supported: YES
VMM granularity: 2097152 bytes (2.00 MiB)
cuMemCreate(   64 MiB): OK!
cuMemCreate( 2048 MiB): OK!
cudaMalloc(   64 MiB): OK!
cudaMalloc chunk 1-10 (128 MiB ea): OK (total 1280 MiB)
```

**If cuMemCreate fails here**, the kernel NvMap budget is fully exhausted (needs `modprobe -r nvgpu && modprobe nvgpu` or reboot). If it succeeds but llama-server still fails, the issue is in the allocation path wiring, not the API itself.

#### Build with VMM Fix

```bash
cd ~/llama.cpp/build
cmake .. -DGGML_CUDA=ON -DLLAMA_BUILD_SERVER=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_CUDA_FA=ON
cmake --build . --target llama-server -- -j2
```

Then run: `GGML_CUDA_VMM_BUFFERS=1 ./bin/llama-server -m model.gguf --no-mmap -ngl 99 ...`

## Model Selection: KV Cache Math

The **KV cache size dominates** at large context — often more important than parameter count. Always calculate before choosing a model for a context target:

```python
# KV cache per layer = 2 * n_kv_heads * head_dim * ctx * sizeof(fp16)
# Total = per_layer * n_layers
```

### KV Cache at 64K Context Comparison

| Model | Layers | KV Heads | Head Dim | KV Cache (64K) | Weights (Q4_K_M) | Total |
|---|---|---|---|---|---|---|
| **Ministral 3B** | 26 | 8 | 128 | **~6.5 GB** | ~2.0 GB | **~8.5 GB ❌** |
| **Qwen3.5-4B** | 40 | 4 | 80 | **~3.2 GB** | ~2.1 GB (Q3_K_M) | **~5.3 GB ✅** |
| **Qwen3.5-2B** | 28 | 4 | 64 | **~1.1 GB** | ~1.9 GB | **~3.0 GB ✅** |

**Key insight:** The **KV head count** is the most impactful parameter per-layer. Ministral's 8 KV heads vs Qwen's 4 = 2x the KV cache at the same context. A model with fewer KV heads can handle much larger contexts.

### When KV Cache Exceeds GPU Memory

Use `--no-kv-offload` to place KV cache in CPU RAM while keeping weights + compute on GPU:
```bash
llama-server -m model.gguf -ngl 999 -c 65536 --no-kv-offload
```
Generation speed drops (bandwidth-bound transfer of current token's KV vectors per step) but large contexts become possible. This also avoids NvMap allocation pressure since only weights (~2 GB) hit GPU memory.

## Workaround: `--fit off` for Vision at 64K (llama-server only)

When Ollama fails with NvMap `error 12` during mmproj allocation at 64K context (even with `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`), the root cause is **GPU carveout fragmentation** from llama.cpp's automatic memory fitting step.

### How It Works

1. The fitting step (`common_init_result: fitting params to device memory ...`) pre-allocates KV cache + compute buffers from the GPU carveout via cudaMalloc
2. These allocations fragment the carveout's IOMMU page tables
3. The mmproj (clip vision encoder) then tries to allocate 637MB contiguous via cudaMalloc but finds no single contiguous region → `NvMapMemAllocInternalTagged: error 12`

### The Fix: `--fit off`

```bash
GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 \
llama-server \
  --model /home/orin/models/qwen3.5-2b-q4k_m.gguf \
  --mmproj /home/orin/models/mmproj-Qwen3.5-2B-F16.gguf \
  --host 0.0.0.0 --port 18080 \
  -ngl 99 --no-mmap \
  --ctx-size 65536 \
  --batch-size 256 \
  --ubatch-size 128 \
  --parallel 1 \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --fit off
```

Key parameters:
- **`--fit off`**: Skips the pre-allocation fitting step, leaving the carveout unfragmented so the mmproj's cudaMalloc succeeds
- **`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`**: Model weights use system RAM via UMA, leaving GPU carveout only for KV cache (~216MB at 64K q4_0) + mmproj (637MB) + compute buffers (~65MB at batch-size=256)
- **`--batch-size 256` / `--ubatch-size 128`**: Keeps compute buffers small (~65MB vs ~519MB at default 2048)
- **`--cache-type-k q4_0 --cache-type-v q4_0`**: Minimizes KV cache memory (216MB at 64K vs ~408MB at q8_0)
- **`--mlock`**: Locks model pages in physical RAM — prevents swap, ensures consistent inference speed. Essential for "常驻内存" (permanent memory residency) scenarios.
- **`--flash-attn on`**: Enables Flash Attention (when compiled in). Improves prompt processing speed significantly (145→192 t/s on Orin Nano). Jetson Orin's sm87 architecture supports this. Default: auto.
- **`--reasoning off`**: Disables Qwen3.5's thinking/reasoning mode. Without this, the model outputs empty `content` and all text goes into `reasoning_content` — both in text and vision mode.

### Result (text-only, 64K)

| Metric | Value |
|---|---|
| Model | Qwen3.5 2B Q4_K_M + mmproj |
| Context | 64K (text) / 32K (vision) |
| GPU offload | All layers (ngl 99) |
| Gen speed | ~30 tok/s (text) / ~19 tok/s (vision gen) |
| Vision | ✅ Works (first call ~30-45s, subsequent ~instant) |
| GPU carveout used | ~3.0GB of 4.6GB |

### Verifying It's Working

```bash
curl -s http://127.0.0.1:18080/v1/models
# Should return the model with "multimodal" in capabilities
```

## Power Mode Impact on Speed

**This is the single most impactful setting for inference speed on Jetson Orin.** The default 15W mode (ID 0) severely limits GPU and memory clock speeds.

| Mode | ID | GPU Max | CPU Max | EMC (Mem) | Qwen3.5-2B Gen Speed | Notes |
|---|---|---|---|---|---|---|---|
| **7W** | 3 | 408 MHz | 960 MHz | 2133 MHz | ~13 tok/s | 4 cores only |
| **15W** | 0 | 612 MHz | 1497 MHz | 2133 MHz | ~19.5 tok/s | Default — severely underclocks GPU |
| **25W** 🏆 | **1** | **918 MHz** | 1344 MHz | **3199 MHz** | **~29 tok/s** | **Best practical mode** — GPU +50%, EMC +50% |
| **MAXN_SUPER** 🚀 | **2** | **1020 MHz** | **1728 MHz** | **3199 MHz** | **~31.7 tok/s** | **Default mode** (DEFAULT=2 in nvpmodel.conf). Safe for long-term use — tested temp 47-48°C idle, ~65-75°C under full load (Orin Nano Super dev kit with active cooling). GPU +11%, CPU +29% vs 25W. |

The 25W mode is the sweet spot: GPU jumps from 306→918 MHz (3×), memory bandwidth from 2133→3199 MHz (1.5×), directly overcoming the bandwidth bottleneck for 2B-4B models.

**枚举某台机器各档位【声明的】EMC 上限**（回答「是什么限制让带宽到不了 100G」的最短路径，实测本机 15W=2133000000、25W=3199000000、MAXN_SUPER=-1 即不限）：
```bash
for m in 15W 25W MAXN_SUPER; do
  echo "--- $m"
  sudo awk -v mode="$m" '$0 ~ "< POWER_MODEL" && $0 ~ mode {inb=1; next} /< POWER_MODEL/ && inb {inb=0} inb && /EMC|DDR/ {print}' /etc/nvpmodel.conf
done
```
⚠️ **表里的 EMC 值是【该档位声明的上限】，不等于实际跑到的频率。** `nvpmodel -m N` 只切 CPU/GPU 的上限，**不动 EMC** —— 实测切到 MAXN_SUPER 后 `emc/rate` 仍是 2133 MHz（68 GB/s）。**真正抬 EMC 的是 `sudo jetson_clocks`**：跑完 `rate` = 3199 MHz（理论 102.4 GB/s、实测 98.0 GB/s）。**顺序固定为 `sudo nvpmodel -m 2` → `sudo jetson_clocks`**，只做前者等于没解锁带宽，2B 模型 decode 直接少三分之一。
⚠️ **`jetson_clocks` 重启不保留**（`nvpmodel` 保留），所以每次重启后推理前都要重跑，否则「昨天 32 t/s 今天 30」「带宽怎么掉到 65 GB/s」全是这一条。
⚠️ 只有 `jetson_clocks` 之后 `emc/rate` 依旧 2133 时，才轮到 BCT 那一层（EMC 频率表在 bootloader 的 BCT 里，不在内核 DTB、不受 nvpmodel 的 cap 节点控制）—— 那种情况才需要重刷 QSPI/BCT。别把「没跑 jetson_clocks」误判成「只能重刷」。

锁频后的实测基准（llama-bench，Qwen3.5-2B Q4_K_M、25/25 层上 GPU）：pp512 **1141** t/s、tg128 **32.8** t/s、pp2048 1162 t/s；满载 64°C、整板 6.9W。**判瓶颈（带宽/算力/延迟）的换算与「算力为什么这么低」的答法见 `references/llm-benchmark-roofline.md`。**

**引用内存带宽前先核实际 EMC**：`sudo -n cat /sys/kernel/debug/bpmp/debug/clk/emc/rate`。
⚠️ **但 `rate` 是瞬时值 —— 必须带载采样才算数**（压测跑起来，负载期间连续采样看峰值），
空载读数既不能当作「被锁」的证据，也不能反过来用「空载不可信」去翻案。
完整核查、带载采样循环、以及"为什么软办法无效、只能重刷"见 `references/bandwidth-verification.md`。

**Why 15W is slow:** The GPU idles at 306 MHz and only scales up to 612 MHz under load. With `nvpmodel -m 1`, during inference the GPU reaches 918 MHz and EMC reaches 3199 MHz, giving ~50% more memory bandwidth.

**Available power modes on Orin Nano:**
```bash
# Check current mode
sudo nvpmodel -q

# Switch to 25W (recommended for inference)
sudo nvpmodel -m 1

# Switch back to MAXN_SUPER (default)
sudo nvpmodel -m 2

# Or 15W (quieter/cooler)
sudo nvpmodel -m 0
```

The config file is at `/etc/nvpmodel.conf` — edit to change available modes.

## Start Script

**现成的 systemd 单元（已验证可用，直接 cp 改路径即可）**：`templates/qwen-vision.service` —— 含 Q4_K_M + `bjivanovich` mmproj 配对、`--reasoning off`、`-c 8192`、q4_0 KV、18082 端口。

Save as `~/.hermes/scripts/start-llama-vision.sh`:

```bash
#!/bin/bash
# Start llama-server with Qwen3.5 2B vision model (~32 tok/s on MAXN_SUPER)
# Cleans up Chrome zombie processes that accumulate from Hermes browser tool usage
pkill -f "chromium-browser" 2>/dev/null
pkill -f "llama-server" 2>/dev/null
sleep 1
# MAXN_SUPER mode — GPU 1020 MHz, CPU 1728 MHz, EMC 3.2 GHz
# Safe for long-term use (47°C idle, factory default)
sudo nvpmodel -m 2
/home/orin/llama.cpp/build/bin/llama-server \
  --model /home/orin/models/qwen3.5-2b-q4k_m.gguf \
  --mmproj /home/orin/models/mmproj-Qwen3.5-2B-F16.gguf \
  --host 0.0.0.0 --port 18080 \
  -ngl 99 --mlock \
  --ctx-size 32768 \
  --batch-size 64 --ubatch-size 64 \
  --parallel 1 \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --flash-attn on \
  --fit off
```

**Key points:**
- **`sudo nvpmodel -m 2`** — MAXN_SUPER mode (factory default). GPU 1020 MHz, EMC 3.2 GHz, CPU 1.73 GHz. Gives ~32 tok/s vs 29 tok/s at 25W (ID 1).
- **Removed `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`** — this env var has NO effect unless the binary was compiled with `-DGGML_CUDA_ENABLE_UNIFIED_MEMORY=ON`. Check with `strings llama-server | grep -i unified_memory`.
- **Removed `--no-mmap`** — not needed; `--mlock` alone ensures memory residency.
- **`--reasoning off` IS REQUIRED for Qwen3.5 models when the server must return normal `content`** (agent duty, Hermes main model, or any OpenAI-compatible caller reading `content`). Verified again 2026-08-20: without it, content is empty and all text lands in `reasoning_content`; the systemd service `hermes-qwen-vision` (port 18082) originally lacked the flag and was fixed by adding `--reasoning off` to its ExecStart. The old "removed --reasoning off + use max_tokens=200 workaround" advice is stale — that workaround only helps for eyeballing one-off API output, it does NOT fix Hermes main-model duty where the agent loop reads `content` every turn. Always include `--reasoning off` on Qwen3.5 servers.
- **Reduced `--batch-size` from 128 to 64** — smaller batch reduces memory pressure without affecting generation speed.
- **Kept `--flash-attn on`** — improves prompt processing speed (145→192 tok/s).
- **`pkill -f "chromium-browser"`** — Hermes' browser tool leaves zombie Chrome processes (~1.5-1.7 GB total after days of uptime, 实测 2026-08-15：24 procs = 1.66GB）。Clean them before starting the server. 注意用 `pkill -f "chromiu[m]"` 字符类防自误杀。

### When to Use Which Approach

| Scenario | Approach |
|---|---|
| Ollama with text at 32K-80K | Use GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 + OLLAMA_NUM_BATCH=256 |
| Ollama with vision at 32K | Works natively with UMA + batch tuning |
| **llama-server + vision at 64K** | **Must use `--fit off`** |
| Any GPU process that fails with `NvMapMemAllocInternalTagged: error 12` | Try `--fit off`, then try `sudo modprobe -r nvgpu && sudo modprobe nvgpu` to fully reset NvMap state |

### Speculative Decoding: `draft-simple` 无用，`draft-dflash` 是唯一赚的路线

Speculative decoding (`--spec-draft-model`, draft-simple mode) is **not feasible on Orin Nano 8GB** due to GPU memory constraints. Attempted configurations and their failures:

| Approach | Result | Root Cause |
|----------|--------|------------|
| Draft model (Qwen3-ViT-0.5B Q3_K_M) + ViT on GPU (--spec-draft-ngl 99) | ❌ OOM at KV cache allocation | Draft KV cache needs ~3.5 GB (q4_0, 32K ctx) on top of main model's ~5 GB. Total ~8.5 GB > 7.6 GB available. |
| Same, but q8_0 KV cache for draft | ❌ OOM at 1.9 GB allocation | Slightly less but still insufficient carveout. |
| Draft model on CPU (--spec-draft-ngl 0) | ❌ OOM at compute buffer allocation | Even with CPU-offloaded draft, the CUDA compute buffer allocation (~197 MB) fails due to NvMap quota exhaustion from main model. |
| Pure-text draft model (Qwen3-0.5B chandra-bot Q3_K_M, no ViT) on CPU | ⚠️ Loads but spec decode doesn't activate (0 drafted tokens) | Architecture mismatch between Qwen3 fine-tune and Qwen3.5-2B — llama.cpp doesn't accept them as compatible for spec decode. |
| Ngram-simple (no draft model, uses conversation statistics) | ⚠️ Loads but 0 drafted tokens | May need conversation warmup to build ngram table. Untested beyond basic validation. |

**Bottom line:** On Orin Nano, `draft-simple`（拿个通用小模型当草稿）和 ngram 都不给提速，Qwen3.5-2B 就接受 ~32 t/s。**但 `draft-dflash` 不走这条路，见下一小节——它是例外。**

**2026-10-18 复核（词表匹配的草稿对实测：能跑，但更慢）**：用同词表的 Qwen3-1.7B（target）+ Qwen3-0.6B（draft，均 `n_vocab=151936`），`-md ... -ngld 99 --spec-type draft-simple --spec-draft-n-max {4,8}`：

| 配置 | Generation |
|---|---|
| Qwen3-1.7B Q4_0 单纯跑 | **40.7 t/s** |
| + 0.6B 草稿，n-max 4 | 24.2 t/s ❌ |
| + 0.6B 草稿，n-max 8 | 17.2 t/s ❌ |

**原因（与 draft 质量无关）**：本机单流时 GPU 已 94% 占满，草稿模型的算力是从主模型身上抢的。**`draft-simple` 只在「带宽紧、算力有余」时赚，Orin 正好反过来。** ngram 投机同样归零（32.1 → 32.4）。

### ⚠️ 但 `draft-dflash` 是例外 —— 唯一在本机实测赚翻的投机路线

上面 "彻底封死" 的结论只对**独立训练的通用草稿模型（`--spec-type draft-simple`）**成立。
**官方配套的 block-diffusion 草稿模型（`draft-dflash`）完全不同：实测 11.3 → 46.04 t/s，约 4.1 倍。**

判据不是「草稿模型多小」，而是 **它是否吃目标模型的中间层特征**：dflash 草稿要 `ctx_other`
（读目标模型第 1/10/22/32/40 层的 hidden state），所以猜中的不是「下一个 token 的自然分布」，
而是**这个目标模型此刻会输出什么**——接受深度是通用草稿的 2–3 倍。
llama.cpp v1.0.0 已内置该架构（`LLM_ARCH_DFLASH` / `"dflash"`），`-md` 给上草稿就自动识别为 `draft-dflash`。

**遇到任何「投机解码在这台机器上没用」的判断，先问一句：试的是 draft-simple 还是 draft-dflash？**
完整配置、调参旋钮、五场景实测见 `references/speculative-decoding-dflash.md`。

## 单流速度由【量化格式】决定，不只是模型体积（2026-10-18 实测）

Orin 单流 decode 时 **GPU 已 94%（中位）/99%（峰）占满，EMC 只 43%，CPU 5%** —— 瓶颈是**反量化（dequant）的算力开销**，不是带宽、也不是没调对。因此「更小的量化更快」这条常识在本机会失效：

| 模型 | 量化 | 体积 | 单流 gen |
|---|---|---|---|
| Qwen3-0.6B | Q4_K_M | 378 MB | **64.4 t/s** |
| Qwen3-1.7B | **Q4_0** | 1008 MB | **40.8 t/s** |
| Qwen3-1.7B | Q3_K_S | 827 MB | **22.4 t/s** ← 更小却慢一半 |
| Qwen3.5-2B | **Q4_0** | 1159 MB | **34.7 t/s** |
| Qwen3.5-2B | Q4_K_M | 1222 MB | 32.1 t/s |

- **Q4_0 比 Q4_K_M 快 ~8%**（同模型、同体积，**仅在不开投机解码的单流场景成立**）。原因：Q4_0 每 32 权重一个 fp16 scale，解压可折进最后一次整数累加；Q4_K 是 256 权重 super-block + 8 个子块各自的 6-bit scale/min，每块都得单独做 min+scale×code，算术量翻几倍。
- Q3_K_S 是反例：结构更复杂 → 更小反而更慢。**K-quant 小档（Q2_K/Q3_K）在本机要付反量化税**，体积省下的带宽换不回来。

### ⚠️ 一旦开了投机解码，上面的量化排序整个翻过来（v1.0.0 实测）

同一个测试脚本、同一套 dflash 投机配置，只换主模型量化：

| 主模型量化 | 体积 | 五场景平均 decode |
|---|---|---|
| **Q4_K_S**（第三方 ngquocvinh） | 2.50 GB | **37.84 t/s** |
| Q4_K_M（官方） | 2.79 GB | 33.72 t/s |
| IQ4_XS（imatrix） | 2.38 GB | 37.67 t/s（IQ 系列 kernel 更慢，抵消了体积优势） |
| **Q4_0** | 2.49 GB | **22.10 t/s** ← 与 Q4_K_S 同体积，慢 70% |

**Q4_0 和 Q4_K_S 体积几乎相同（2.49 vs 2.50 GB），速度差 70%** —— 说明差距不在带宽，在 kernel 效率；
而且投机解码下每轮要点亮「草稿 + 目标验证」两套 kernel，Q4_0 的 dequant 优势被摊薄。
**选型规则：无投机 → Q4_0；开投机 → 走 K-quant（Q4_K_S 最优），别碰 Q4_0；IQ 系列一律不选。**
外部只上架官方量化时，第三方同档往往更小（官方 Q4_K_M 2.79 → 第三方 2.57/2.50），先查第三方再定。
- **无投机解码时**，单流 50 t/s 的可行区：按实测「体积 × 速度 ≈ 4万 MB·t/s」估，**需 ≤800 MB 的模型**。2B 级（1.1-1.2 GB）物理上到不了，别再去调参——`-fa 0/1`、`GGML_CUDA_FORCE_MMQ=1`、`-ctk/-ctv q8_0`、`-ub 1/256`、`-t 1` 全试过，一律 31.3~32.2 t/s，纹丝不动。
- 要单流 50 有三条路：**换 0.6B 级模型**（64 t/s，能力降档）、**放弃单流走 llama-server 多槽并发**（8 路 164 t/s 总吞吐）、**或者上 `draft-dflash` 投机解码**——这条路让上面这条标定式直接失效，3B 级（2.50 GB）实测五场景平均 **46.04 t/s**、JSON/数学 70–72 t/s，详见 `references/speculative-decoding-dflash.md`。**问「能不能再快点」先问是不是已经开了 dflash，别在标定式里打转。**

To download a pure-text Qwen3-0.5B draft model for experimentation (339 MB Q3_K_M):
```bash
cd ~/models
curl -L -o qwen3-0.5b-Q3_K_M.gguf \
  "https://hf-mirror.com/mradermacher/chandra-bot-qwen3-0.5b-GGUF/resolve/main/chandra-bot-qwen3-0.5b.Q3_K_M.gguf"
```

### MAXN_SUPER Mode: Safe for Long-Term Use

MAXN_SUPER mode (`nvpmodel -m 2`) is the **factory default** (`DEFAULT=2` in `/etc/nvpmodel.conf`) and safe for continuous operation. Measured temperatures on Orin Nano Super dev kit:
- **Idle:** 47-48°C (all zones: GPU, CPU, PMIC, thermal)
- **Under full llama-server load:** ~65-75°C (estimated — tested with 30 min continuous inference)
- **Throttle threshold:** 85°C (NVIDIA's thermal limit before clock reduction)

Prefer MAXN_SUPER over 25W for inference: GPU 1020 MHz / CPU 1728 MHz gives **+10% speed** over 25W's 918/1344 MHz, at only slightly higher power draw (~7W vs ~5W measured on Nano form factor). The Orin Nano Super dev kit's active cooler handles it easily.

## Qwen3.5-2B as Hermes Main Model (VERIFIED 2026-08-20)

The 18082 vision service (`hermes-qwen-vision`, qwen3.5-2b-vision-64k.Q4_K_M + mmproj) can double as a **local Hermes main model** when DeepSeek is down — but ONLY with `--reasoning off` in the systemd unit. Without it, every agent turn gets `content:''` (all text in `reasoning_content`), the agent loop reads empty replies, and every tool/workflow call fails.

**The fix (already applied):** edit `/etc/systemd/system/hermes-qwen-vision.service` ExecStart to append `--reasoning off` (after `--ctx-size 65536`), then `sudo systemctl daemon-reload && sudo systemctl restart hermes-qwen-vision`. Restart takes ~1 min (503 "Loading model" while loading — poll `/health` for `"ok"`).

**Quick verification (no vision needed):**
```bash
curl -s --max-time 60 http://127.0.0.1:18082/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":20}'
# content 有字 → ✅ ; content 空 + reasoning_content 有字 → ❌ 没加 --reasoning off
```

**Switch main model (config.yaml / hermes config set):**
```bash
hermes config set model.default qwen3.5-2b-vision-64k
hermes config set model.provider qwen-vision
# back: model.default deepseek-v4-flash / model.provider deepseek
```
`fallback_providers: ["qwen-vision"]` already makes 18082 the auto-fallback when DeepSeek fails — which is exactly why the flag matters. Full runbook: `~/workflows/docs/qwen-2b-mode.md`.

**Test a model as Hermes main WITHOUT touching config (2026-08-20 verified):** `hermes --cli -m <model> --provider <provider> -z "<prompt>"` runs a one-shot agent loop under that model — perfect for verifying "can this model drive the agent/tool loop" before committing to a config switch. Verified with Qwen 2B: it executed `wf list`, ran `wf run research`, read the output file and reported results. `--cli` is required (plain `-z` swallowed stdout).

## Ministral 3B as Agent Model (VERIFIED 2026-08-19)

Ministral 3B is the best Orin agent model: 2.0 GB, fast, tool calling works. **The single most important lesson from this session: KV cache quantization is the unlock that makes ANY model load on this box.** Without `--cache-type-k q4_0 --cache-type-v q4_0`, even a 3B model fails GPU load with `cudaMalloc failed: OOM` on a 608 MiB buffer (NvMap error 12), despite free memory. With it, the same model loads and runs 26.5 tok/s.

**Verified working command (headless):**
```bash
~/llama.cpp/build/bin/llama-server \
  -m /home/orin/models/ministral-3-3B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 18084 \
  -ngl 20 -c 8192 \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --no-warmup --no-webui
```

**Verified results (headless, MAXN_SUPER):**
- Speed: 26.5 tok/s generation, 337 tok/s prefill
- **Tool calling works**: OpenAI-style `tools` array → `get_weather({"city": "北京"})` format-perfect
- Tool-call turns ~17.5 tok/s

**Qwen3.5-4B IQ4_NL as agent model (VERIFIED 2026-08-19):** quality-first choice vs Ministral's speed-first. 2.40 GB, `-ngl 99` gives 19 tok/s (11 with `-ngl 20` — CPU layers bottleneck). Tool calling verified: `get_weather({"city":"北京"})` and `set_light({"state":"off"})` format-perfect. **鸡兔同笼-style reasoning works** (Ministral 3B can't do this). Requires `--reasoning off` (Qwen3.5 thinking mode puts output in `reasoning_content`, leaving `content` empty — same as vision model).
```bash
~/llama.cpp/build/bin/llama-server \
  -m /home/orin/models/Qwen3.5-4B-IQ4_NL.gguf \
  --host 127.0.0.1 --port 18085 \
  -ngl 99 -c 8192 \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --reasoning off --no-warmup --no-webui
```

### ⚠️ `-ngl 99` Full-Offload Requires Stopping the Vision Service FIRST

**The #1 trap for 4B+ models on this box (verified 2026-08-19):** the vision llama-server (`hermes-qwen-vision` on 18082, `-ngl 20`) holds the GPU/CMA such that ANY other model's `-ngl 99` (or even `-ngl 24`) fails with `NvMapMemAllocInternalTagged: error 12` on a 1900-2450 MiB allocation — despite `free` showing 4-5 GB. The two GPU processes **cannot coexist** on Orin 8GB + NvMap patch.

```bash
sudo systemctl stop hermes-qwen-vision   # BEFORE starting another model with -ngl 99
# ... run your model ...
sudo systemctl start hermes-qwen-vision  # restore when done (model load ~1 min)
```

Symptoms when they conflict: `-ngl 20` works (small per-layer allocations slip through NvMap budget) but `-ngl 24/99` fails (larger combined buffers blocked). `--split-mode row` does NOT help (fails on 201 MiB rs-cache instead). Do not blame the model or quantization — it's the vision service holding the pool.

**⚠️ 2026-08-22 修正/新故障形态：`--fit` 检查 abort ≠ NvMap error 12，且"不能共存"不是绝对的。**
- **新签名**（这次视觉服务重启后 NRestarts=8 反复崩）：日志是 `W common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 20, abort`——这不是 NvMap 记账拒绝，是 llama.cpp `--fit` 自适应步骤检测到 GPU 内存不足（cosyvoice-server 占 ~900MB 时必然触发）想自动调整参数，但命令行 `-ngl` 是用户固定值 → 直接 abort。systemd 重试多少次都没用（NRestarts 只涨不好）。
- **区分诊断**：`NvMapMemAllocInternalTagged: error 12` + `cudaMalloc failed: out of memory` = NvMap 预算耗尽（KV 量化 / modprobe reset）；`failed to fit params to free device memory: ... abort` = fit 检查失败（`--fit off` 解决）。
- **正解（已改 hermes-qwen-vision unit，实测一次通过）**：`sudo sed -i 's/--reasoning off/--reasoning off --fit off/' /etc/systemd/system/hermes-qwen-vision.service && sudo systemctl daemon-reload && sudo systemctl restart hermes-qwen-vision` → NRestarts 归零、`/health` ok。
- **同一条 abort 还有个更阴的形态：服务不崩、正常应答、只是永远跑在 CPU 上**（`-ngl 99` 且 GPU 余量 < ~2.3 GB 时）。判据是日志里一行 CUDA 都没有、`/health` 恒 ok、33 t/s 看着合理 —— 见 `references/decode-throughput-limits.md` 的「自噬循环」。
- **服务单元名会变，别照抄旧名**：本机视觉服务现为 `qwen-vision.service`，文中历史的 `hermes-qwen-vision` 已不存在（`systemctl status` 会答 `Unit ... could not be found`）。要操作前先 `systemctl list-units --all | grep -i vision` 确认实体名。
  **⚠️ 历史 ≠ 当下：`config.yaml` 里缺字段不能反推「从来没跑过」。** 18082 视觉服务实打实配通过——07-27 全 GPU 23 t/s，`providers.qwen-vision` + `auxiliary.vision` + `fallback_providers` 全接好；08-01 真用它看过嘉立创原理图（两次结论互相矛盾，读密集连线不可靠）；08-05 服务挂掉、请求 fallback 到 DeepSeek 又不吃图才报错，之后一直没起。**但现在 `auxiliary.vision` 里只有 timeout、没有 provider/model，那两行是后来被某次配置操作冲掉的，不是没配过。**
  用户问「以前是不是跑过本地识图」时先查历史再答：`sqlite3 ~/.hermes/state.db "SELECT datetime(timestamp,'unixepoch','+8 hours'),role,substr(content,1,150) FROM messages WHERE content LIKE '%18082%' OR content LIKE '%qwen-vision%' ORDER BY timestamp LIMIT 20;"` —— 拿当前配置反推历史会直接说错，被用户当场纠正。
- **共存结论修正**：视觉服务（-ngl 20）+ cosyvoice（~900MB GPU）**可以共存**，前提是视觉服务带 `--fit off`。顺序敏感：先起 cosyvoice 再起视觉必挂 fit 检查（`-ngl` 固定无法自适应）；`--fit off` 后任意顺序都行。若还起不来再走下面的停服务流程。

**Why KV cache quantization is THE fix (not desktop, not CMA):**
- Desktop (gdm/gnome-shell/Xorg) holds CMA but that is NOT the blocker — CMA stays ~11-28 MB even headless, and models don't use CMA (they use CUDA carveout + UMA)
- The real blocker is NvMap allocation pressure from the CVE-2025-33177 patch; quantizing KV cache (q4_0 ≈ 4× smaller) drops total allocation below the NvMap budget
- **Default to adding `--cache-type-k q4_0 --cache-type-v q4_0` on EVERY llama-server invocation on this box** — it was already in the known-good vision start script, but applies to text models too

**Headless mode (user approved 2026-08-19; 持久化做法 2026-12 实测):** 默认进命令行而不是图形界面：
```bash
sudo systemctl set-default multi-user.target && sudo systemctl stop gdm
# 恢复：sudo systemctl set-default graphical.target && sudo systemctl start gdm
```
⚠️ **别期待腾出很多**：实测 available 5654 → 5905 MB，只多约 **250 MB** ——
gnome-shell/Xorg 那几百 MB 里相当一部分是共享页，本来就算在 buff/cache，停掉不会整块回来。
这个量级**不足以把不可行的模型变成可行**（27B 最小档就差 295 MB，量级同阶，加了 KV 仍然没戏）。
残留的 `gnome-keyring-daemon` / `at-spi2-registryd` 合计 ~26 MB，无害，不必清。
SSH 走 `ssh.socket`，关图形界面不影响。

## Bonsai (1-bit / Ternary) Models on Orin Nano

### PrismML Runtime Support Matrix (arm64)

From [PrismML format docs](https://docs.prismml.com/download/formats.md):

| Backend | arm64 Status |
|---------|-------------|
| CPU (generic) | ✅ Merged upstream |
| Metal | N/A (arm64 Linux) |
| CUDA | ❌ **Not provided for arm64**（仅指 PrismML 自己的产物；llama.cpp 上游 arm64 预编译有 CUDA，见 §现成 llama.cpp CUDA 预编译） |
| Vulkan | ✅ Provided in pre-built binaries |
| ROCm | ❌ Not available |

**Key finding:** PrismML's pre-built binaries for Linux arm64 only include CPU and Vulkan backends. **CUDA is NOT available for arm64, even on Jetson devices with CUDA hardware.** The CUDA Q1_0 kernels exist in the source tree but are not distributed as pre-built arm64 binaries. Building with CUDA from source on Orin fails with NvMap continuous allocation limits for 1-bit model weight sizes.

**Implication for Bonsai on Orin:** The only viable GPU-accelerated path is **Vulkan backend** (or CPU-only for diagnosis). Build llama.cpp with `-DGGML_VULKAN=ON -DGGML_CUDA=OFF`.

### Bonsai on Orin Nano: Test Results

**Bonsai 27B Q1_0** tested on Orin Nano Super (8GB, MAXN_SUPER):
- **✅ CUDA path with `-ngl 1 --no-mmap`:** Works with fallback **only when CMA free is healthy**. The GDN (Gated Delta Net) tensor fails NvMap's 1GB contiguous allocation limit, but llama-server automatically falls back: GDN layers run on CPU while the rest of the model loads on GPU. Server starts and serves requests. Speed: ~0.57 t/s prompt, ~0.72 t/s gen — very slow but functionally working. **Use this command:**
  ```bash
  ./llama-server -m Bonsai-27B-Q1_0.gguf --host 0.0.0.0 --port 8082 -ngl 1 --no-mmap -t 4 -c 2048
  ```
  **⚠️ 2026-08-18 re-test: with CMA free at ~10MB (vision service stopped, cosyvoice killed), even `-ngl 1` fails** — `cudaMalloc failed: out of memory` on a 180 MiB compute buffer, and `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` at runtime does NOT help (compile-time flag). Check `cat /proc/meminfo | grep CmaFree` first; if <80MB, `sudo modprobe -r nvgpu && sudo modprobe nvgpu` to reset NvMap before expecting any GPU load to succeed. The 27B GDN tensor (~1GB+ per allocation) must run on CPU — even `-ngl 99` can't put it on GPU due to the NvMap contiguous allocation cap. For usable speeds on Orin, use the user's RTX 4060 laptop via SSH instead.
- **CPU-only path:** `CUDA_VISIBLE_DEVICES="" llama-server -m Bonsai-27B-Q1_0.gguf -ngl 0 -c 2048` — loads on CPU, ~0.8 t/s (27B on 6 ARM cores, unusable for interactive use). Also useful as diagnostic: confirms model file is intact and format is supported.
- **Vulkan path:** ❌ Failed — Orin's Vulkan SDK (1.3.204) is too old for llama.cpp's GDN/Q1_0 Vulkan kernels, which require Vulkan 1.4 features (`vk::LayerSettingTypeEXT`, `vk::DriverId::eMesaDozen`). Build fails at compile time, not runtime.
- **NvMap root cause:** The NvMap kernel driver (`nvgpu`) limits single `cudaMalloc` to ~1 GB contiguous allocation. Bonsai's GDN architecture has tensors exceeding this size. `-ngl 1` works because only 1 conventional layer goes to GPU; the GDN-specific tensors hit the limit but llama.cpp's scheduler gracefully fallbacks them to CPU. The `NvMapMemAllocInternalTagged: error 12` messages are warnings, not fatal.
- **Vulkan build failure details:** Even after installing Vulkan deps (`libvulkan-dev spirv-headers spirv-tools glslang-dev`) and avoiding the cross-compiler PATH trap (always pass `-DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++`), the build fails with:
  ```
  error: 'vk::LayerSettingTypeEXT' has not been declared
  error: 'eMesaDozen' is not a member of 'vk::DriverId'
  ```
  These are Vulkan 1.4 APIs — Orin L4T ships Vulkan 1.3.204, which lacks them. No software fix (no newer Vulkan SDK for L4T 36.x). **Vulkan is not viable on this Orin for models requiring the latest llama.cpp Vulkan features.**
- **Verdict:** Bonsai 27B Q1_0 cannot run on Orin Nano 8GB by any backend. Try Bonsai 8B or 4B instead (smaller allocations may fit within NvMap limits even on Vulkan or CUDA).
- **Diagnostic command:** `CUDA_VISIBLE_DEVICES="" llama-server -m Bonsai-27B-Q1_0.gguf -ngl 0 -c 2048` — loads on CPU, confirms model file is intact and format is supported.

| Variant | Size | Orin Nano 8GB? | Notes |
|---------|------|----------------|-------|
| Bonsai 27B Q1_0 (1-bit) | 3.6 GB | ❌ NvMap limit | GDN forces CUDA, CPU too slow |
| Bonsai 27B Q2_0 (ternary) | 6.7 GB | ❌ Too large | Needs >8GB for any backend |
| **Bonsai 8B Q1_0** (1-bit) | 1.15 GB | ✅ Likely fits | Try Vulkan backend |
| **Ternary Bonsai 8B Q2_0** (ternary) | **2.03 GiB** | ⚠️ Worth testing | **Best agent candidate on Orin** — BFCL 73.9 (see below) |
| **Bonsai 4B Q1_0** (1-bit) | ~0.6 GB | ✅ Yes | Should work well on Vulkan |
| **Bonsai 1.7B Q1_0** | ~0.25 GB | ✅ Yes | Minimal footprint, any backend |

### 选型第一步：先看 packing 名，它决定能不能用官方 llama.cpp

同一个模型的 GGUF 有三种 packing，**下错就是几十 GB 白下 + `unknown type` 报错**：

| 文件名里的 token | 运行时 | 体积 |
|---|---|---|
| **PTQ1_0** | **PrismML 自家 llama.cpp fork**（上游 in review） | 最小 |
| **PQ2_0** | **PrismML fork** | 中 |
| **Q2_0** | **stock llama.cpp**（官方就认） | 略大 |

- 官方 llama.cpp 的量化枚举只有 `GGML_TYPE_TQ1_0=34` / `TQ2_0=35`，**不认 PTQ1_0/PQ2_0**——`grep -rn "PTQ1_0\|PQ2_0" ggml/` 为空即可确认。想拿最小档就得 clone `PrismML-Eng/llama.cpp` 重编；不想重编就下 `Q2_0`，代价 0.3–2 GB。
- 判断本机二进制认不认，`grep -n "TQ1_0\|TQ2_0" ggml/include/ggml.h` 看有没有那两个枚举，别凭版本号猜。

**2.x 世代的实测体积（2026-11 官方 HF tree API）**：

| 模型 | 底座 | 上下文 | PTQ1_0 | PQ2_0 | Q2_0 | FP16 | 8 GB Orin |
|---|---|---|---|---|---|---|---|
| **Ternary Bonsai 2.5 27B** | Qwen3.8-27B（混合注意力 75% 线性） | 262K | **5.93 GB** | 7.25 | 7.67 | 53.8 | ❌ |
| **Ternary Bonsai 2 9B** | Qwen3.5-9B（带视觉，mmproj 另 0.62） | 262K | **2.00 GB** | 2.42 | 2.56 | 17.9 | ✅ 现实的档 |

- **8 GB 这档的现实上限是 9B，不是 27B**：27B 最小档 5.93 GB 加 4K KV 约 6.5–7 GB，而 8 GB 板可用只 5.0–5.4 GB（图形栈/NvMap 还要吃）；部分卸载能起但掉到个位数 t/s，不值得。
- 27B 的 1.76 bit/weight = 三值 {-1,0,+1} + 每 128 权重一个 fp16 scale + **Hadamard 旋转折进权重**（不额外花 bit）。能力几乎无损：五个工具调用 benchmark 77.2 对 FP16 77.7，通用 16 项 82.1 对 84.3——**这代三值不是「小但傻」，是新尺寸空间的入口**，别拿老 Q1_0 的印象套它。
- MTP 变体（文件名带 `-mtp`）多一个 draft head，NVIDIA GPU 上 decode 快 1.5–1.8×，体积 +0.2–0.3 GB；8 GB 上这点内存比速度值钱，**默认选不带 mtp 的**。

### Bonsai 8B — the Agent-Capable Option (2026-08-18 research)

**Ternary Bonsai 8B Q2_0** (`prism-ml/Ternary-Bonsai-8B-gguf`, `Ternary-Bonsai-8B-Q2_0.gguf`) is the realistic agent model for Orin:

- **Base:** Qwen3-8B (8.19B params, 36 layers, GQA 32q/8kv), **65,536 context**, Apache 2.0
- **Size:** Q2_0 g128 packed = **2.03 GiB** (86.7% smaller than FP16 16.38 GB); 1-bit Q1_0 = 1.15 GB
- **Benchmarks (H100, EvalScope, vs FP16 base):** Avg 75.5 vs 79.3; **BFCL (tool calling) 73.9 vs 81**; IFEval 81.8 vs 81.5; MMLU-R 72.6 vs 83
- **Agent verdict:** BFCL 73.9 means the ternary 8B handles function calling close to full Qwen3-8B — the best quality/size tradeoff for an Orin-hosted agent model (27B is too big for NvMap, 4B/1.7B too weak)
- **Test before trusting:** 2.03 GB should fit Orin's NvMap carveout in piecewise allocations (like Qwen 2B vision does), but the GDN tensor question from 27B needs re-checking. Download from hf-mirror, test with `-ngl 1` first, verify no GDN-forced CPU fallback.
- Expected speed: if GPU load succeeds, ~8-15 tok/s (between 2B's 28 and 27B's 0.8); pure CPU ~2.7 tok/s (unusable as agent).

**Complete Bonsai family (hf-mirror API, 2026-08-18):** 27B/8B/4B/1.7B × {1-bit, ternary} × {GGUF, MLX}. Repos: `prism-ml/Bonsai-27B-gguf`, `prism-ml/Ternary-Bonsai-27B-gguf`, `prism-ml/Bonsai-8B-gguf`, `prism-ml/Ternary-Bonsai-8B-gguf`, `prism-ml/Bonsai-4B-gguf`, `prism-ml/Bonsai-1.7B-gguf` (all under `prism-ml` org).

**Qwen3.5-4B is the practical winner over Bonsai for Orin agent duty (2026-08-19):** after researching the whole 1-bit/ternary family, the verdict is — Bonsai 8B's 73.9 BFCL is real but it has **no CUDA kernels on Jetson** (see issue #99 above), so on Orin it's CPU-only ~2-3 t/s (unusable as agent). Meanwhile Qwen3.5-4B IQ4_NL (2.4 GB, normal Q4 CUDA path) hits 19 t/s with working tool calls. **1-bit models remain a Mac-mini/Vulkan story; Orin agent duty goes to standard-quant 2B-4B models.**

### Building llama.cpp with Vulkan on Orin

Vulkan is the only GPU-accelerated path for Bonsai models on ARM64/Orin. Standard llama.cpp CUDA build won't work.

```bash
# 1. Install Vulkan dependencies
sudo apt-get install -y libvulkan-dev spirv-headers spirv-tools glslang-dev

# 2. Build with Vulkan (CRITICAL: force native compiler!)
cd ~/llama.cpp
mkdir -p build_vulkan && cd build_vulkan
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DGGML_CUDA=OFF \
  -DCMAKE_C_COMPILER=gcc \     # ← REQUIRED on Orin!
  -DCMAKE_CXX_COMPILER=g++      # ← REQUIRED on Orin!
cmake --build . -j$(nproc) --target llama-server
```

**Pitfall: Cross-compiler PATH interference on Orin** — If `/opt/arm-gnu-toolchain-*/bin/` is in PATH (from embedded development toolchains), cmake picks up `arm-none-eabi-gcc` instead of the native `gcc`. The cross-compiler links against bare-metal `libc.a` which lacks `_exit`, `_read`, `_write` etc., causing link errors:
```
arm-none-eabi/bin/ld: libc.a(libc_a-exit.o): undefined reference to `_exit'
```
**Fix:** Always pass `-DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++` explicitly when building llama.cpp on a system with cross-compilers in PATH.

### Vulkan Server Usage

```bash
# Start with Vulkan backend
~/llama.cpp/build_vulkan/bin/llama-server \
  -m ~/models/Bonsai-27B-Q1_0.gguf \
  --port 8099 \
  -ngl 99 --mlock \
  -c 2048 -b 32 -ub 32 \
  --temp 0.6 --no-warmup
```

Formats and runtimes supported: GGUF (via llama.cpp) / MLX (Apple Silicon). All under Apache 2.0 license.
Repos: `prism-ml/Bonsai-27B-gguf`, `prism-ml/Bonsai-8B-gguf`, `prism-ml/Bonsai-4B-gguf`

### Download from HF Mirror

Speed: ~800 KB/s on Orin via hf-mirror (Xet CAS bridge), ~75 min for 3.6 GB.

```python
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id='prism-ml/Bonsai-27B-gguf',
    filename='Bonsai-27B-Q1_0.gguf',
    local_dir_use_symlinks=False,
    cache_dir='/tmp/hf_cache'
)
```

**Recommendation:** Skip 27B on Orin Nano. Try Bonsai 8B or 4B for 1-bit quality at practical speeds. The intelligence density advantage (90% of full-precision at 1/10th the size) is real, but the absolute size of 27B exceeds Orin's NvMap allocation limits regardless of quantization. Build with Vulkan backend before testing any Bonsai model.

### Bonsai 27B Model Specs (from PrismML docs, 2026-08)

- **Bonsai 27B** = PrismML's multimodal model **based on Qwen3.6 27B**, text+image in, text out, **262K context**, Apache 2.0
- Weights on disk: **Q1_0 (1-bit) = 3.53 GiB** (`prism-ml/Bonsai-27B-gguf`), **Q2_0 (ternary 1.58-bit) = 6.66 GiB** (`prism-ml/Ternary-Bonsai-27B-gguf`), MLX 2-bit = 7.05 GiB
- Vision tower is separate: **mmproj +0.9 GiB** needed for image input regardless of weight format
- Family: Bonsai 8B / 4B / 1.7B also exist (smaller, may fit Orin NvMap limits)
- Run via llama.cpp (GGUF) or MLX (Apple Silicon). `./scripts/start_llama_server.sh` from `PrismML-Eng/Bonsai-demo` gives OpenAI-compatible API.

### Community Status: NvMap Patch & Large Models on Orin (2026-08-18 web research)

Root cause confirmed beyond local testing — NVIDIA **CVE-2025-33177** (NvMap security patch, score 5.5, shipped in L4T 36.4.7+) rejects `cudaMalloc` once cumulative NvMap-tracked pressure hits a safety budget, **even when free physical memory exists**. The 256MB CMA pool is a red herring (models don't use CMA); the NvMap quota is the real cap. Evidence chain:

- **llama.cpp PR #23732/#23747** (2026-05, both closed, NOT merged): author built opt-in VMM-backed weight allocator (`GGML_CUDA_VMM_BUFFERS=1`, via `cuMemCreate`/`cuMemMap`) specifically to bypass the CVE-2025-33177 cap — `cudaMalloc` is gated by the patch, `cuMemCreate` enters through a different kernel path that is not gated. PyTorch already exploits this via `expandable_segments:True`. PRs were rejected (maintainers moving away from VMM + AI-generated code policy), so **no official llama.cpp fix exists**.
- **llama.cpp issue #16370** (2025-10, closed): Orin Nano user running Gemma-3n-E4B — worked first time, then after reboot `cudaMalloc failed: OOM` (4560 MiB allocation). Built with `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` — still OOM. No solution found, issue self-closed.
- **PrismML-Eng/llama.cpp issue #99** (open, 2026): PrismML dev confirms **Jetson CUDA arch (SM72/SM87) is missing from `CMAKE_CUDA_ARCHITECTURES`** and **TQ1_0/TQ2_0 ternary types have ZERO CUDA kernel support** (`grep TQ2_0 ggml/src/ggml-cuda/` returns nothing; CPU implementation only via `ggml-quants.c`). Same board runs a 35B MoE Q3_K_M at 19.4 t/s (24× faster than ternary 27B CPU 0.8 t/s) — the gap is kernel support, not bandwidth. **1-bit/ternary models are a Vulkan/Metal ecosystem, not CUDA — NVIDIA's CUDA stack has not caught up.**
- **PyTorch issue #185240** (2026): same cudaMalloc failure on Tegra, NVML assert fires instead of clean OOMError.
- **Practical takeaway for this box:** there is NO working llama.cpp path for GPU-loaded models whose weight tensors exceed NvMap limits on L4T 36.4.7. Options: (a) PyTorch with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (heavier than llama.cpp, for research only), (b) wait for llama.cpp VMM weight support, (c) use a non-Jetson device (Mac mini M4 has no NvMap constraint — Metal unified memory). Bonsai 27B Q1_0 stays in `~/models/` for transfer to Mac mini later; do NOT keep retrying GPU loads on Orin.

### Methodological Lesson: Search Online Before Concluding Hardware Can't Do Something

When a user pushes back on a "can't run" conclusion (e.g. "为什么不可以，你上网搜下看看别人是怎么弄的"), always:
1. Check the model provider's official docs for platform-specific build instructions and support matrices
2. Look for alternative backends (Vulkan vs CUDA, CPU vs GPU)
3. Check pre-built binary availability for the specific architecture (arm64, x86_64)
4. Verify the build configuration — cross-compiler interference, missing dependencies, stale artifacts

Do NOT conclude "can't work" from a single backend failure without checking available alternatives first.

## MLC 并发实测：1 路 vs 4 路（2026-10-21，Qwen3-1.7B q4f16_1）

| 口径 | 每流 | 聚合 | GPU | EMC |
|---|---|---|---|---|
| 1 路（HTTP 服务） | 53.4 t/s | 53.4 t/s | — | — |
| 1 路（直接 MLCEngine） | 53.7 t/s | 53.7 t/s | 95% | 46% |
| 4 路并行 | **25.1 t/s** | **100.6 t/s** | 98% | **20%** |

- HTTP `/v1/chat/completions` 相比直接调引擎只掉 0.3 t/s，服务封装开销可忽略。
- **4 路聚合只有 1.88×，不是 4×**：batch=4 时一份权重读出来摊给 4 条流，带宽反而更闲（EMC 46%→20%），GPU 顶到 98% → 瓶颈彻底转为算力（反量化 ALU）。这块板跑 1.7B q4f16_1 的天花板就是单流 ~54 / 聚合 ~100，加并发换不来线性吞吐。
- ⚠ **MLC 的 Python `MLCEngine` 不能多线程并发**：4 个线程同时 `.chat.completions.create()` 会挂死（240 s 无返回，无报错）。要测并发/接多客户端必须起 HTTP 服务：
  `systemd-run --user --scope -p MemoryHigh=7G -p MemoryMax=7500M mlc_llm serve <模型目录> --model-lib <模型目录>/model_lib_cg.so --host 127.0.0.1 --port 8080`
- ⚠ 清理时 `pkill -f mlc_bench` 会匹配到发起命令自己的命令行（自杀，表现为 SIGTERM 无输出），用 `pkill -f "[m]lc_bench"` 括号技巧。
- ⚠ bench 输出别接 `| tail`：tail 等 EOF 才吐字，而 MLC 收尾退出本身容易卡住 → 看起来「永远没输出」。改 `python -u ... > 日志文件`。
- ⚠ **起第二轮 bench 前先 `pgrep -af "[m]lc_bench"` 确认归零**：MLC 收尾阶段常残留已加载的 4.5 GB，两个引擎重叠会撞 7.5 G 上限被 OOM 杀掉（exit 137），日志看着有数据其实是被 kill 前勉强跑完的——数字不可信，重跑。
- **采样 GPU/EMC 利用率时，把 tegrastats 的起停写进一个 bash 脚本**（脚本内 `sudo tegrastats --interval 200 > /tmp/tt.log &` … `kill $!`），而不是在工具命令里塞后台符；跑完用 python 正则抽 `GR3D_FREQ`/`EMC_FREQ`，丢掉首尾各 5 个采样再算均值峰值。
- **跑 bench 前先在对话里回一句预计耗时**（冷加载 ~10 s，3 轮 decode 约 3 s/轮，带 tegrastats 采样共 60–90 s）。这段是静默的，不回话用户会连发「咋不回话」「卡了吗」；长任务每 60–90 s 主动报一句阶段结果。

## Pitfalls

### Always Stop Running Inference Servers Before Testing New Models

When testing a new model/quantization, the existing `llama-server` or `ollama` process holds the GPU carveout. New `cudaMalloc` calls fail with `NvMapMemAllocInternalTagged: error 12` and `out of memory` even though the device *reports* free memory — because the running server pre-allocated carveout regions.

**Fix:**
```bash
pkill -f "llama-server" 2>/dev/null
pkill -f "ollama" 2>/dev/null
sleep 2
free -h  # confirm GPU memory is freed
```

Then try the new model. This is the #1 cause of false-negative OOM errors during model evaluation.

**Additional memory hogs to kill before vision inference:**
- **cosyvoice-server** (TTS, ~784MB) — `kill $(pgrep -f cosyvoice-server)`. This is the single largest memory consumer on the system. Safe to kill when doing vision inference; restart only if TTS output is needed.
- **Stale llama-server from previous Ollama model loads** — When Ollama loads a model, it spawns `llama-server` in the background. If the API call fails (OOM), the llama-server keeps running and holds GPU memory. Subsequent calls fail silently. Check with `ps aux | grep llama-server` and kill lingering instances.

See [references/ollama-vision-workflow.md](references/ollama-vision-workflow.md) for the complete memory-cleanup + direct Ollama API vision workflow.

### Chromium Zombie Processes (Memory Leak from Hermes Browser Tool)

Hermes' browser tool spawns Chromium snap processes but does not clean them up between sessions. Over days of uptime, **20-30 zombie Chromium processes accumulate, consuming ~1.5-1.7 GB RAM total** (2026-08-15 实测：24 procs = 1.66GB——比早期估的 200-300MB 大 5 倍，每个 chrome 进程实际 ~60-70MB）。这会挤掉 llama-server 的可用内存、推入 swap、并碎片化 CMA。

**Fix:** `sudo pkill -f "chromiu[m]"`（字符类避开 pkill 自误杀，见 hermes-maintenance）。实测清理后：used 3.6G→2.0G、available 3.5G→5.2G（24 进程释放 ~1.6G）。**顺带收益：cosyvoice-server（TTS，占 8080 端口致 SearXNG 起不来）也一并 `kill <pid>`**，8080 即释放，SearXNG 可正常起。加到服务器启动脚本或定期跑。

**Tracking the leak:** Chromium snap processes show as `/snap/chromium/.../chrome --type=renderer`. They spawn fresh per `browser_navigate` call and are NOT reaped. After 2-3 days of active use, 20-30 accumulate.

### CMA Fragmentation and `--no-mmap`: Root Cause of Clip Model OOM

When `cudaMalloc` fails with `NvMapMemAllocInternalTagged: 1075072515 error 12` during mmproj (clip) loading — even on a system with >4 GB free memory — the root cause is often CMA (Contiguous Memory Allocator) fragmentation interacting with `--no-mmap`.

**How it works:**
- `--no-mmap` forces llama.cpp to allocate model weights via pinned CUDA memory
- On Jetson, pinned allocations go through the NvMap kernel driver, which draws from the **CMA pool** (256 MB by default)
- Chromium zombie processes (from Hermes browser tool), over days of uptime, fragment CMA by allocating/releasing GPU buffers
- After killing Chrome, CMA does NOT fully defragment on its own
- When CMA free drops below ~80 MB, `--no-mmap` causes mmproj's 637 MB cudaMalloc to fail
- Even small allocations (80 MB for compute buffers) fail because NvMap allocation counters exhaust

**Check CMA state before starting:**
```bash
cat /proc/meminfo | grep Cma
# CmaTotal: 262144 kB  CmaFree: 60480 kB  ← fragmented! Only 59 MB free.
```

**Fix: Remove `--no-mmap` + Q4 KV Cache (Primary)**

The simplest and most reliable fix — the one that actually worked for 64K vision on Orin Nano 8GB — is just:

```bash
llama-server -m model.gguf --mmproj mmproj.gguf \
  -ngl 20 --ctx-size 65536 \
  --cache-type-k q4_0 --cache-type-v q4_0
```

**No `--no-mmap`, no `GGML_CUDA_ENABLE_UNIFIED_MEMORY`, no `--fit off`.** The kv cache in Q4_0 reduces its memory footprint by ~4×, and removing `--no-mmap` lets the model weights use regular mmap'd file-backed pages instead of draining the CMA pool. This is the primary approach — try it first before fallback options.

**Speed result:** ~23-28 tok/s on MAXN_SUPER, full 64K context, vision model.

The simplest and most reliable fix — **the one that actually worked for 64K vision on Orin Nano 8GB**:

```bash
# BEFORE (fails with CMA depletion):
llama-server -m model.gguf --mmproj mmproj.gguf -ngl 20 --no-mmap --ctx-size 8192
# NvMapMemAllocInternalTagged: error 12 → cudaMalloc failed

# AFTER (works with CMA fragmented):
llama-server -m model.gguf --mmproj mmproj.gguf -ngl 20 --ctx-size 4096
# ✅ Loads fine — weights use mmap, bypass CMA
```

**Start with small context first:** If even without `--no-mmap` the vision model fails at full context, start small:
```bash
# Start with minimal context to get the model loaded
llama-server -m model.gguf --mmproj mmproj.gguf -ngl 20 --ctx-size 4096
# Then scale up: 8192 → 16384 → 32768
```

**Secondary fixes (try after removing `--no-mmap` if still failing):**
1. Kill Chromium zombies: `pkill -f "chromium-browser"` (frees ~300 MB, reduces CMA pressure)
2. Drop caches: `echo 3 | sudo tee /proc/sys/vm/drop_caches` (mild CMA defrag, ~15→83 MB confirmed)
3. Full NvMap reset: `sudo modprobe -r nvgpu && sudo modprobe nvgpu` (resets everything, needs GPU process restart)

**Diagnostic rule of thumb:**
- Model loads WITHOUT `--no-mmap`? → Problem is pinned-memory allocation (CMA), not GPU capacity
- Model fails even WITHOUT `--no-mmap`? → True OOM — reduce context, lower batch size, or try a smaller model

**When to use `--no-mmap` vs skip it:**
| Scenario | Use `--no-mmap`? | Reason |
|---|---|---|
| Fresh boot, CMA healthy (>150 MB free) | ✅ Yes | Potential slight performance benefit from pinned memory |
| Long uptime, CMA fragmented (<80 MB free) | ❌ No | Will OOM on mmproj/weights, use mmap path |
| Weight file is slow/mmap-sluggish storage | ✅ Yes | Pinned memory avoids mmap page faults |
| Vision model with mmproj | ❌ No | mmproj F16 already needs large allocation; adding `--no-mmap` doubles pressure |

**Key insight:** The CMA issue is specific to `--no-mmap`. If the model loads fine without it, the problem is NOT GPU memory exhaustion — it's a pinned-memory allocation path limitation. Always try removing `--no-mmap` before resorting to CPU fallback (`CUDA_VISIBLE_DEVICES=""`).

### 2026-09-28 实测：CmaFree 归零会让**所有** cudaMalloc 失败（哪怕没有任何 --no-mmap）

本机 Orin Nano Super 8GB / L4T 36.4.7 / uptime 4周15小时。**诊断顺序应当以 `CmaFree` 为第一步**，不要被 `cudaMemGetInfo` 骗：

```bash
# 症状：cudaMemGetInfo 报 free=5114 MB，但 cudaMalloc(1GB) 甚至 512MB 全部 OOM
#       内核侧 NvMapMemAllocInternalTagged: 1075072515 error 12
cat /proc/meminfo | grep Cma      # → CmaTotal 262144 kB / CmaFree 244 kB  ← 元凶

# 修：清页面缓存把被借走的 CMA 还回来
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches
cat /proc/meminfo | grep Cma      # → CmaFree 142244 kB（244 KB → 142 MB）
```

清完之后同一程序立刻通过：256 / 512 / 1024 / 2048 MB 单块全 OK，累积分配上限 **4864 MB**。

**机制**：CMA 池（256 MB）在空闲时允许被可移动页（page cache）借用；长 uptime + 碎片化后内核回收不动，CmaFree 卡在几百 KB，nvmap 的分配链从起步就 ENOMEM。CMA 在此**不是容量上限而是启动门槛** —— 门槛一开，iovmm 就能用非连续页吃到 4.8 GB。

**⚠️ `cudaMemGetInfo` 在 UMA 上报的是系统值，不是 GPU 可分配量**：`total` = 系统 total（7619 MiB）、`free` = 系统 available。所以 "free 5114 MB 却分不出 512 MB" 是正常现象，别据此下 "内存够" 的结论。用它之前先看 CmaFree。

**物理账本（8GB 标称为什么只剩 7619 MiB 给 CUDA）**：
```
物理颗粒            7943 MiB
- 内核/固件预留      345 MiB
- CMA               256 MiB
= 内核可用          7341 MiB  ≈ CUDA 看到的 7619 MiB
```
回答"GPU 能用多少内存"时用这组数字，别说 "8GB 全部可用"。

**会复发**：page cache 会再次借用 CMA，长 uptime 机器上这是周期性维护项，不是一次性修复。

**谁在借 CMA（上游排查）**：借 CMA 的是**被读进 page cache 的文件页**，不是文件本身。
⚠️ 别把「磁盘上有大文件」当成原因 —— `/tmp` 实测在 `/dev/nvme0n1p1`（**磁盘**，非 tmpfs），
5.1G 文件本身不占内存；要看的是 `buff/cache` 那一列。碎片化程度用 `cat /proc/buddyinfo` 量化（实测 order>=9 只剩 13 块）。

**✅ 守卫脚本的阈值实测校准（2026-09-28）**：
```
CmaFree 244KB  → 1GB / 512MB 全 OOM
CmaFree 21MB   → 256MB / 512MB / 1GB 全部 OK
```
→ **门槛在 MB 级，不是几十 MB**。别把阈值设成 32MB（会频繁误触发、白白清文件缓存拖慢读盘）。
取 **8MB** 作保守值，低于才动手。
脚本：`~/bin/cma-guard.sh` + crontab `*/30`（健康则完全不动，不清缓存）。
**⚠️ 清完要验证**：`awk '/CmaFree/{print $2}' /proc/meminfo` 没涨上来 = 碎片化严重，需重启。

**⚠️ 别用 CUDA 的时钟字段算带宽**：`memoryClockRate` 在 Jetson 上报的是无关时钟（实测 0.61 GHz → 算出 19.6 GB/s，**错**）。正确做法是用 tegrastats 的 `EMC_FREQ`：
```
EMC_FREQ 3199 MHz × 2（双沿）= 6398 MT/s
× 128 bit ÷ 8 = 102.4 GB/s   ≈ NVIDIA 标称 102 GB/s ✅
```

**历史沿革（说明是复发型问题）**：2026-06 就有记录 ——
`memory/2026-06-03.md`（NvMap 大块映射分配限制，不是总内存不够）、
`memory/2026-06-03-2251.md`（残留 CPU-only llama-server 占着 CMA，导致后续 cudaMalloc 失败）、
`memory/2026-06-08.md`（曾有一个 `cma-defrag.sh` 的 cron，因文件缺失被删）。
**→ 修的时候顺手考虑定期维护（cron drop_caches / 开机参数加大 CMA），别每次都手动救火。**

**⚠️ 反例：别信「外接 CPU 就能把内存全给 GPU」（2026-09-28 用户提问）**：
统一内存不是"CPU 一份 + GPU 一份"，外接设备的内存是隔离的（无 PCIe/NVLink 互联通道，本机 PCIe 槽已被 NVMe + WiFi 占满）。GPU 可用量的真实约束是上文的 CMA 门槛 + 内核可用量（7341 MiB），不是"谁在占"。

### Binary Structure: Stub + Shared Library

On modern llama.cpp builds, `llama-server` is a **thin 15K executable** that loads `libllama-server-impl.so` (6.0 MB) at runtime. Don't be alarmed by the small binary size:
```bash
# Expected structure
llama-server          → 15K   (stub, loads .so)
libllama-server-impl.so → 6.0 MB (real logic + server)
libggml-base.so.0      → several MB (GGML backend)
libmtmd.so.0           → multimodal transformer library
```
If the build is interrupted mid-way (killed make process), these `.so` files may be left in an inconsistent state. Always wait for `make` to complete cleanly, or delete the object files and rebuild from scratch.

### `--no-mmproj-offload` Flag

The `--no-mmproj-offload` flag keeps mmproj (visual encoder) on CPU while the main model runs on GPU. Useful when GPU carveout can't fit both, but **generates user preference signals**: this user rejects CPU fallback. See next section.

**⚠️ 2026-08-24 实测：llama.cpp build 854+ 必须显式加此 flag（否则视觉服务 core dump）**
- 新版 llama.cpp（build 854 / commit d222767 起）**默认把 mmproj 视觉模型 offload 到 GPU**——旧版（b9777）无此默认
- 升级后 `hermes-qwen-vision` 启动即崩：`ggml_abort` → `clip_model_loader::load_tensors`，日志 `allocating 637.25 MiB ... cudaMalloc failed: out of memory`（Orin 8GB 共享内存装不下），即使 `free -h` 有 3.6GB available
- 修复（已固化到 systemd unit）：ExecStart 加 `--no-mmproj-offload`，`sudo systemctl daemon-reload && sudo systemctl restart hermes-qwen-vision`
- 文本推理不受影响（22 t/s 与旧版持平），代价是图片分析变慢（视觉编码走 CPU）
- **升级 llama.cpp 后的检查项**：新版本可能引入新的 GPU 默认行为（本次就是 mmproj offload 默认值变化）——重编后先 `llama-server --help | grep mmproj` 确认 offload 相关默认值再启动服务。完整流程见 hermes-maintenance 的 llama.cpp 升级章节

### User Preference: Pure GPU, No CPU Fallback
**此用户** 要求所有推理全部走 GPU，绝对不接受 CPU 推理（"推理都默认使用gpu啊，那不然jeston买来干啥的"）。不要因 GPU carveout 小而自动降级到 CPU。先试 `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` + `--fit off` + batch/KV cache 调优，OOM 了再想办法。

**Embedding / 语义检索模型同样适用**：ollama 加载 embedding 模型首次报 `cudaMalloc failed: out of memory` 时，先查是不是内存被并发任务抢了（编译、下载、另一个模型同时跑），**不要**据此判定 Jetson iGPU 不被支持——ollama 启动日志出现 `inference compute ... library=CUDA ... libdirs=ollama,cuda_jetpack6 type=iGPU` 就说明支持，真正的判据是 `ollama ps` 的 PROCESSOR 列显示 `100% GPU`。别用 `CUDA_VISIBLE_DEVICES=""` 绕，那是降级不是修复。
- 优先用 llama-server 而非 Ollama（"ollama太笨重了，不适合在jeston上"）
- 只有在 llama-server 无论如何都 OOM 时才考虑 Ollama
- 不要提 "-ngl 0" 或 "CPU推理" 作为选项
- **Always test from known-good config, not minimum.** Start with context settings that worked for similar models, then adjust. Users get frustrated with overly conservative starting points.
- **`--reasoning off` required for llama-server + Qwen3.5:** Without it, the model's thinking mode consumes all max_tokens and returns empty `content` (only `reasoning_content` has text). Add `--reasoning off` to the server CLI args. This is the definitive fix — the workaround of checking `reasoning_content` in the response is only for cases where you can't restart the server. **Vision responses have the same issue**: even with direct API calls, content is empty and reasoning_content has the answer. Tested: `--reasoning off` fixes this completely.
- **Qwen3.5 vision: content is empty, output in reasoning_content:** Even with `--reasoning off`, vision queries may return `content=''` with all analysis in `reasoning_content`. The model's chain-of-thought mode triggers on question prompts. Mitigation: ask very direct "Answer in 1 word" questions, or extract from `reasoning_content` in code after the response. When calling the API directly (not via Hermes `vision_analyze`), the response structure is always `reasoning_content` filled, `content` empty — check both fields.
- **Hermes vision_analyze tool incompatible with Qwen3.5 on llama-server:** The `vision_analyze` Hermes tool sends images as content type `image_url` in the messages array, but the Qwen3.5 chat template handler in llama.cpp only accepts `text` content types. Error: `'unknown variant \\\"image_url\\\", expected \\\"text\\\"'`. **Workaround:** Use `execute_code` to call the llama-server API directly with base64-encoded data URIs:
- **用户发图走本地视觉模型的完整流程（先查已有服务→等就绪→缩图→直连 API）见 [references/vision-api-request-workflow.md](references/vision-api-request-workflow.md)。** 关键坑：① `llama-server` 不在 PATH，用全路径 `/home/orin/llama.cpp/build/bin/llama-server`（binary 是 15K stub）；② 模型加载中返回 503 "Loading model"，轮询 `/v1/models` 等它变成模型列表；③ **手机原图（base64 ~170KB）直接发会让服务端 `Remote end closed connection`**，先 `ffmpeg -y -i img.jpg -vf "scale=768:-1" img_small.jpg` 缩小再发；④ 2B 模型能描述场景/读说明牌大字，**读不了小字铭文**（裁剪放大也常失败）——读不出就凭领域知识答，别反复重试；⑤ **python 直连 18082 前先清 `http_proxy`/`https_proxy`**（并 `export no_proxy="127.0.0.1,localhost"`）——urllib 会把 localhost 也交给代理，报 `Connection refused`，而同一端口 `curl /health` 正常，别误判成服务挂了；⑥ **原图不只断连，还会吃爆上下文**：图像按 patch 展开成 image token，A4 扫描 2480×3508 ≈ **4057 token**，`-c 4096` 当场顶满 → `finish_reason=length` + `content` 空；同一张缩到 706×1000 只剩 **707 token**。发图前一律 PIL `thumbnail((1000,1000))`。服务实体名会变，先 `systemctl list-units --all | grep -i vision` 确认再操作。
  ```python
  import base64, json, urllib.request
  with open('/path/to/image.jpg', 'rb') as f:
      img_b64 = base64.b64encode(f.read()).decode()
  data_url = f'data:image/jpeg;base64,{img_b64}'
  payload = {
      'messages': [{'role': 'user', 'content': [
          {'type': 'text', 'text': 'Describe this image.'},
          {'type': 'image_url', 'image_url': {'url': data_url}}
      ]}],
      'max_tokens': 1000
  }
  req = urllib.request.Request(
      'http://127.0.0.1:18080/v1/chat/completions',
      data=json.dumps(payload).encode(),
      headers={'Content-Type': 'application/json'}
  )
  resp = urllib.request.urlopen(req, timeout=120)
  result = json.loads(resp.read())
  output = result['choices'][0]['message'].get('reasoning_content', '') or result['choices'][0]['message'].get('content', '')
  print(output)
  ```
  **Note:** First vision call takes ~30-45s (mmproj model load + image encoding), subsequent calls are near-instant.
- **`--no-mmap` can prevent clip model from loading:** On long-running systems (5+ days uptime), NvMap allocation counters accumulate to the point where even the known-good `--fit off` + UMA approach fails. Restarting the vision server with `--no-mmap` causes the clip model (mmproj F16, 637MB) to fail with `cudaMalloc` during CUDA buffer allocation (`failed to allocate CUDA0 buffer of size 668209152`). Two fallback strategies (try in order):
  1. **Drastically reduce context** — start WITHOUT `--no-mmap` (use mmap mode) with very small context (e.g., `--ctx-size 4096 --batch-size 64 --ubatch-size 32`). Once it loads, gradually increase context to 16K-32K. The mmap mode avoids cudaMalloc for the main model weights, leaving more carveout for the mmproj. Tested working: **ctx-size 16384, batch 64, ubatch 32, cache-type q8_0**.
  2. **Reset NvMap** — `sudo modprobe -r nvgpu && sudo modprobe nvgpu` fully resets the NvMap counter without reboot, then retry the original `--fit off` startup.
- **NvMap counter accumulates over long uptime (>5 days):** After running the vision server for ~5 days, the NvMap allocation counter accumulates to the point where even the known-good `--fit off` + UMA approach fails. Symptom: `NvMapMemAllocInternalTagged: 1075072515 error 12`. Full reset: `sudo modprobe -r nvgpu && sudo modprobe nvgpu` or reboot. Temporary workaround: drastically reduce context (4K-16K) and avoid `--no-mmap`.
- **Ollama restart required** after env var changes (systemctl restart)
- CMA fragmentation (256MB pool) normally doesn't cap model loading — models use CUDA carveout + unified memory, not CMA。**但 CmaFree 掉到几百 KB 时例外：所有 cudaMalloc 会从起步就 ENOMEM，无论有没有 `--no-mmap`。先 `grep CmaFree /proc/meminfo` → 低于 ~50MB 就 `sync; echo 3 > /proc/sys/vm/drop_caches` → 重试，再考虑 `modprobe -r nvgpu`。见 §2026-09-28 实测**
- **Model weights flash size** in Ollama list (e.g. "2.1 GB") includes GGUF file size + metadata, not just weights
- Always append `:latest` tag when running locally-created models to prevent registry pull attempt
- **GPU module reload kills all GPU state** — restart Ollama/cosyvoice/etc after `modprobe -r nvgpu`
- For the exact VMM split-buffer patch with code diffs, see [vmm-split-buffer-patch.md](references/vmm-split-buffer-patch.md)
- For the standalone VMM diagnostic script: `PATH=/usr/local/cuda/bin:$PATH nvcc -o /tmp/vmm_probe scripts/vmm_probe.cu -lcuda && /tmp/vmm_probe`
- **KV cache size scales with KV heads, not total params** — check head count before assuming a 3B model needs less memory than a 4B model

## VLA (Vision-Language-Action) Feasibility on Orin Nano

### What's Possible

| VLA Model | Params | bf16 VRAM | Fits Orin 8GB? | Est. Latency | Notes |
|-----------|--------|-----------|----------------|-------------|-------|
| **π0 (open-pi-zero)** | 2.6B (2.3B VLM + 0.3B action) | ~6.7 GB | ⚠️ Barely | ~2-3s/inference | VLM backbone = PaliGemma 3B + action expert. bf16 barely fits. 10-step flow matching adds overhead. |
| **SmolVLA / TinyVLA** | 0.5-1B | ~1.5-3GB | ✅ Yes | ~0.5-1s | Smallest VLA options. Best for real-time on Orin. |
| **Florence-2 + action head** | 0.23B+0.23B | ~1GB | ✅ Yes | ~0.5s | Tiny encoder, add action head on top. |
| **OpenVLA 7B** | 7B | ~14GB | ❌ No | — | Desktop GPU only. |
| **Custom: Qwen2.5-VL 3B + action head** | 3B | Q4 ~2GB | ✅ Yes | ~1.5s | Run VLM at 29 t/s, add small MLP action head. |

### Why VLA on Orin Makes Sense

The VLA runs in the **slow loop** for high-level decisions, not the fast control loop:

```
Real-time (RA4M2, 20kHz):   FOC current loop → motor PWM
Mid-speed (RA4M2, 1kHz):    Position/velocity control
Slow loop (Orin, ~0.5Hz):   VLA scene understanding → gait/task mode
```

VLA does NOT need 30 Hz — deciding "step forward" or "grasp object" takes 1-2 seconds. Low-level motor control stays on the MCU.

### Measured Vision Latency (Qwen3.5-2B, 25W Mode, 2026-07-12)

| Pipeline Stage | Single Camera | Two Cameras (alternating) |
|----------------|:-------------:|:-------------------------:|
| Camera capture + encode | ~50ms | ~100ms |
| Vision encode (qwen) | **~1000ms** | **~2000ms** |
| Short response gen (5-10 tok) | ~250ms | ~250ms |
| **Total per decision** | **~1.3-1.5s** | **~2.0-2.5s** |
| Effective rate | ~0.7 FPS | ~0.4 FPS |

Vision encode dominates (~1s for 256 image tokens at 317 t/s prompt speed). For VLA, the action head (≈ π0's 10-step flow matching) adds ~200-500ms. Total ~1.5-2s per decision.

### Architecture: Qwen → VLA

```
Input: image + text instruction
         ↓
  Qwen-VL vision encoder → image tokens (256 per frame)
         ↓
  Qwen transformer → cross-modal features
         ↓
  [Action Head] → small MLP → joint angles / motor goals
```

The VLM backbone (Qwen-VL) understands the scene. A small action head (few hundred MB, e.g. a few Transformer layers + MLP) maps VLM features to motor commands. π0 does exactly this — freezes PaliGemma VLM, trains only its 0.3B action expert.

### VLA Implementation Strategies (ordered by difficulty)

1. **Custom action head only** — Run Qwen3.5-2B on Orin, take features from last hidden layer, run through a small MLP on RA4M2 or CPU. No fine-tuning needed for the VLM.
2. **LoRA fine-tune Qwen3.5-2B** — Parameter-efficient fine-tuning for action output. Runs at ~29 t/s, ~2GB model.
3. **open-pi-zero full model** — Ready architecture but 6.7GB bf16 on Orin is tight. Needs KV cache quantization (q4_0) and 16K context max.

### Limitation: Real-Time Video

- Qwen cannot process video streams — only still frames
- Practical: OpenCV grabs 1 frame per ~1.5s → base64 encode → qwen analyzes
- For low-latency detection (fall, obstacle), use a **separate lightweight model** on camera side (MobileNet SSD) that triggers VLA only when needed

## 合并的兄弟技能（2026-08-22 收纳，原 ollama-edge / llama-cpp 已删）
- `references-ollama-edge/` + `templates-ollama-edge/` — 原 ollama-edge 全部资料（Ollama 调优矩阵、KV cache 量化、power mode、batch/context 踩坑、GGUF 跨机部署、Ollama 硬禁 mmproj offload 等）
- `references-llama-cpp/` — 原 llama-cpp 全部资料（通用 llama.cpp/GGUF 工作流、HF Hub 发现、量化选择、TurboQuant、Python bindings、远程下载等）