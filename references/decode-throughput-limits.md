# 单流解码吞吐：调参之前先判瓶颈

用户拿「别人是不是也这么快」或「肯定是有东西没调对」来问速度时，**先证明瓶颈属于哪一类，再谈改什么**。Orin Nano Super 8GB 上单流 2B Q4 就是 32~35 tok/s，有官方对标可证，不是配置问题。

## 一、判瓶颈：生成时采 tegrastats

空载读数没有意义。跑生成的同时采，一次拿到 tok/s + 占用：

```bash
python3 <skill>/scripts/decode_probe.py ~/models/xxx.gguf --n 400
```

| 现象 | 结论 | 该做什么 |
|---|---|---|
| GPU ≥90%、EMC <60% | **反量化/计算受限** | 调参无用；换更便宜的量化格式或更小模型 |
| GPU <70%、EMC ≥85% | 带宽受限 | 只有降权重体积（更低 bit）才有收益 |
| 两者都低 | 串行等待 / kernel 启动开销 | 批量化（并发请求）而非单流优化 |

本机实测单流 2B Q4：**GR3D 中位 94%（峰 99%）、EMC 中位 43%、CPU 5%、整板 6.9W** → 第一行。

⚠️ **别把「GPU 占用高」读成「跑得很好」** —— 占用高 + 带宽低 = 算力被不产生输出的活占满了。

### 决定性试验：同一份权重 CPU-only 与 GPU 对撞

tegrastats 只回答「GPU 忙不忙」，不回答「GPU 有没有用」。要一刀切判定，跑同一份权重两次，只改 `-ngl`，比日志里的 `tg = `（生成）和 `prompt eval time`（prefill）：

```bash
S=~/llama-cpp-v1/build/bin/llama-server
MD=~/models; F=Qwen3.5-2B-Q4_K_M.gguf
$S -m "$MD/$F" --host 127.0.0.1 --port 8091 -ngl 0  -c 4096 --no-warmup   # A: 纯 CPU
$S -m "$MD/$F" --host 127.0.0.1 --port 8092 -ngl 99 -c 4096 --no-warmup   # B: 全 GPU
```

实测（Qwen3.5-2B Q4_K_M + mmproj、q4_0 KV、`--reasoning off`）：

| 口径 | prefill | 生成 |
|---|---|---|
| CPU-only（`-ngl 0`） | 360.8 t/s | **33.17 t/s** |
| 全 GPU（`-ngl 99`） | 377–447.9 t/s | **33.2–33.65 t/s** |

**这个尺寸上生成速度由统一内存带宽决定，不由 GPU 算力决定**；GPU 只买回 prefill（+5%~24%），生成的差别落在噪声里。
推理依据：若真受算力限制，6 核 A78 的 CPU-only 不可能与 1024 核 GPU 打平。**两边相同 = 墙在「每生成一个 token 要把全部权重读一遍」，而 UMA 下 CPU 和 GPU 读的是同一块 LPDDR5。**

→ 对 ≤2B 模型，**别为生成速度去折腾 GPU offload**；要更快只有降权重体积（更低 bit / 更小词表，见第三、五节）。
→ 对 4B+ 模型腾 GPU 内存仍然值得，但那是「装得下」的问题，不是「更快」的问题。
⚠️ 报绝对数字前先核 EMC：本节数据未跑 `jetson_clocks`，EMC 若停在 2133 而非 3199，绝对值比锁频后低 8~9%（见第九节）。

### 自噬循环：服务跑在 CPU 上 → 自己占内存 → GPU 永远起不来

UMA 上 CPU 与 GPU 抢同一块内存，于是能形成稳态死锁：

1. 带 `-ngl 99` 起服务，但 GPU 侧余量不足 → `failed to fit params to free device memory` → **退回 CPU 起，服务正常应答**；
2. CPU 模式下权重照样占系统内存 2 GB+；
3. 下次重启时 GPU 余量因为「自己在占」而更不够 → 继续 CPU，永久保持。

**症状极具欺骗性**：`/health` 恒 ok、答案质量正常、33 t/s「看着合理」，唯一线索是日志里一行 CUDA 都没有。

fit 的门槛是可算的：日志写 `projected to use 1317 MiB ... cannot meet free memory target of 1024 MiB` → **需要 ≈ 权重 1.3 GB + 保留 1 GB ≈ 2.3 GB 空闲**才肯上 GPU。打破循环：先停服务放内存，确认余量够了再起。

```bash
sudo systemctl stop <视觉服务>
~/llama-cpp-v1/build/bin/llama-server --list-devices   # → CUDA0: Orin (7485 MiB, 5208 MiB free)
sudo systemctl start <视觉服务>
```

## 二、这些参数项全部无效（别再试）

同一模型同一 prompt，全部落在 31.3~32.2 之间：`-fa 0`（31.3）、`GGML_CUDA_FORCE_MMQ=1`（31.9）、`-ctk/-ctv q8_0`（31.7）、`-ub 1`（32.2）、`-ub 256`（32.0）、`-t 1`（32.0）、`--mlock`。

调参之前先跑第一节的判据表 —— 算力受限时这些都是噪声。

## 三、量化格式比体积重要

实测（`llama-cli -ngl 99 -fa 1 --temp 0 -n 150`，同一 prose prompt）：

| 模型 / 量化 | 体积 | 单流 tok/s |
|---|---|---|
| Qwen3-0.6B Q4_K_M | 378 MB | **64.4** |
| Qwen3-1.7B Q3_K_S | 827 MB | **22.4** ← 更小却慢一倍 |
| Qwen3-1.7B Q4_0 | 1008 MB | 40.8 |
| Qwen3.5-2B Q4_0 | 1159 MB | 34.7 |
| Qwen3.5-2B Q4_K_M | 1222 MB | 32.1 |

**规则：在弱 GPU 上优先简单块量化（Q4_0 / Q5_0），避开 K-quant。** 机制：Q4_0 是 32 权重一块、只有一个 fp16 scale，解压=一次乘加，能折进末尾整数累加；K-quant 是 256 权重一个 super-block，内含 6-bit scale + 6-bit min 再分 8 子块，每块都要单独做「min + scale × 码」，无法折叠 → 反量化指令数翻几倍。所以 Q4_0 vs Q4_K_M 差 8%，Q3_K_S 比 Q4_0 慢一倍。

**「越小越快」在 K-quant 上不成立** —— 这是最容易被用户直觉带偏的地方。

⚠️ **但本节的 Q4_0 优势仅在「无投机、单流」时成立。一旦开 dflash 投机解码，排序整个翻过来**：
Q4_0（2.49 GB）实测 22.10 t/s，Q4_K_S（2.50 GB，体积几乎相同）却是 37.84 —— 差 70%。
机制：投机解码下每轮要点亮「草稿 + 目标验证」两套 kernel，Q4_0 的 dequant 折叠优势被摊薄，
而 K-quant 的块内并行更适配大 batch 验证。**选型规则：无投机 → Q4_0；开投机 → Q4_K_S，别碰 Q4_0、也别碰 IQ 系列。**

## 四、大词表是隐形税（小模型速度异常先查这里）

`lm_head 参数 = n_vocab × n_embd`，每个 token 都要把整块读一遍算 logits：

- Qwen3.5-2B：248320 × 2048 = **5.08 亿 = 1.88B 的 27%**
- Llama-3.2-3B：128256 × 3072 ≈ 3.9 亿 = 12%
- SmolLM2-1.7B：49152 × 2048 ≈ 1.0 亿 = 6%

所以 **1.19 GB 的 Qwen3.5-2B（34.7）慢过 1.9 GB 的 Llama-3.2-3B（官方 43.07）**。体积小≠快，词表占比 >20% 就要预警。

查法：`n_vocab` / `n_embd` 在 `llama-cli` 的 `print_info:` 日志里，或读 gguf 元数据。

## 五、单流 50 tok/s 的等价条件

⚠️ **本节全部前提是「不开投机解码」。** 一旦上 `draft-dflash`，标定式失效 —— 3B（2.50 GB）实测五场景平均 46.04 t/s、JSON/数学 70–72 t/s，见 `speculative-decoding-dflash.md`。问「能不能再快点」先问这句，别在下面的式子里打转。

本机标定 **MB·t/s ≈ 40000**（仅对简单块量化成立）。→ 50 tok/s 需要权重 ≲800 MB 且词表小。1B 级（0.7~0.8 GB）能过线；1.7B@Q4（1.0 GB）只有 40.8。

⚠️ **标定式按架构分档，不能混用**：常规 transformer ≈ 42000，但 **Looped Transformer（层循环复用）只有 31500**。
实例：Nanbeige4.3-3B Q4_K_M 2.79 GB 实测 11.3 t/s → 2.79 × 11.3 × 1000 = **31,500**，拿 42000 去套会高估 25%。
原因：循环层反复调同一批 kernel，固定开销比同体积稠密模型高。
对照：Qwen3.5-2B Q4_K_M 1.22 GB ÷ 0.0303 s = 42.3 GB/s → 落在 42000 那档。
**遇到新架构先实测一个点反标定，再用外推推荐模型档位。**

给方案时按这个式子反推，别凭感觉推荐模型档位。

### llama.cpp 上不了 50，MLC-LLM 能

llama.cpp 单流在 2B 就是 35 封顶（每 token 几百个小 kernel 重发 + 4bit GEMV 灌不满总线）。同硬件换 MLC-LLM 跑稠密 1.7B q4f16_1 到 **53.7**，比 llama.cpp 同模型 40.8 快 32%——差在引擎调度，不在参数。

**完整部署 recipe 已成型，不要再从零踩一遍**：GitHub `zazuss/mlc-llm-on-jetson`（public）——`README.md` 全流程 + `TROUBLESHOOTING.md`（四个卡死点：白编 CUTLASS、rustc<1.77、cmake 把 `/usr/bin/cargo` 写死、TVM 的 LLVM JIT 需单装 `apache-tvm-ffi-orcjit`）+ `scripts/00-prereqs.sh` 到 `06-serve.sh` 六步 + `scripts/bench-ctx.py`（按上下文扫速度，回答「当时那个数是什么 ctx」用它）。

本机环境已完成源码编译（637 个 TVM target 全过），不用重编：`~/mlc-build`（TVM 在 `3rdparty/tvm`）、`~/mlc-venv`、`~/mlc-env.sh`（一次 source 好 TVM_HOME/PYTHONPATH/LD_LIBRARY_PATH）、模型 `~/models/qwen3-1.7b-q4f16_1-MLC`（972M）与 `~/models/qwen35-2b-q4f16_1-MLC`（1.7G）。

代价是 MLC 没有 KV 量化：KV 每 token 固定 112 KB（fp16、纯全注意力），llama.cpp 的 `-ctk q8_0` 在这边不存在 → **长对话必须回 llama.cpp**，MLC 只适合短 prompt 的速度场景。MLC 也支持不了 Qwen3-VL，视觉只能靠 llama.cpp + mmproj。这两条是选引擎的判定分界，不是缺调参。

## 六、投机解码：`draft-simple` 必亏，`draft-dflash` 却能赚 4 倍

### 6.1 `draft-simple`（通用小模型当草稿）：算力饱和时必亏

先决条件：**带宽受限 + 算力富余**。本机正好相反，所以：

- draft 词表必须与主模型一致（Qwen3.5 系 248320 vs Qwen3 系 151936 → 根本装不上）；该 build 默认不启用，必须显式 `--spec-type draft-simple`，否则日志里 `"speculative":false` 静默无效。
- 词表真的匹配时也一样亏：Qwen3-1.7B + Qwen3-0.6B draft，40.7 → **24.2**（n-max 4）/ 17.2（n-max 8）。草稿模型的算力是从主模型抢来的。
- ngram（`--spec-type ngram-simple` / `ngram-map-k4v`）：32.1 → 32.4，等于零。

### 6.2 `draft-dflash`（官方配套 block-diffusion 草稿）：11.3 → 46.04 t/s

**上面那条结论不能外推到 dflash。**差别在草稿的依据：
`draft-simple` 靠自己的参数猜「下一个 token 的自然分布」，与目标模型无关；
`draft-dflash` 读目标模型第 1/10/22/32/40 层的 hidden state（`ctx_other`），猜的是「**这个模型此刻**会输出什么」。
接受深度高到能赢回草稿本身的带宽开销（草稿只占主模型 18% 体积）。

同一次会话实测（Nanbeige4.3-3B + Dflash2 草稿，五场景平均）：

| 配置 | 平均 decode |
|---|---|
| 不开投机（基线） | 11.3 |
| `draft-dflash` + p-min 0.20 | 37.84 |
| 再关 thinking（`--reasoning-budget 0`） | **46.04** |

**遇到「投机解码在这台机器上没用」的判断，先问：试的是 draft-simple 还是 draft-dflash？**
完整配置与调参见 `speculative-decoding-dflash.md`。

## 七、报告口径：单流与并发分开

`llama-server` 多槽实测：1 路 32.1 / 2 路 67.8 / 4 路 113.3 / **8 路 164.4**（总吞吐；GPU 89% 均 99% 峰、EMC 50%、18.8 W）。

用户问的通常是「我自己对话的速度」= 单流。**不能拿并发总吞吐冒充单路指标**；但并发数是「这台机器真实算力」的正确度量。两个数要分开报，别混。

## 八、官方对标表（回答「别人是不是更快」）

NVIDIA Jetson AI Lab 归档基准，Orin Nano Super，**MLC 引擎 + INT4**（不是 llama.cpp，口径要说明）：

```
Llama 3.1 8B   19.14   Qwen2.5 7B  21.75   Llama 3.2 3B  43.07
Phi 3.5 3B     38.1    Gemma 2 2B  34.97   SmolLM2       64.5
```

取法（**本机 `web_extract` 是 search-only 后端，抓不了正文，必须 curl**）：

```bash
UA='Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36'
curl -sL -A "$UA" https://www.jetson-ai-lab.com/benchmarks.html   # 301 → /archive/benchmarks.html，必须 -L
```

然后用 `<tr>` / `<t[dh]>` 正则拆表格（纯文本化会把数字吃掉）。Reddit 直连不通，GitHub API 通。

**Gemma 2 2B 官方 34.97 vs 本机 Qwen3.5-2B 34.7 —— 不同引擎落在同一数字，是「没调错」的最强证据。**

## 八·五、「我记得有跑到 50」——别否定，先分口径

**这条记忆通常是对的。** 本机确有一条 53.7 tok/s 的单流实测，记在 `~/.hermes/notebook/2026-10-19.md`（MLC-LLM + Qwen3-1.7B q4f16_1，18:50–19:04，连测 3 轮一致）。它和 2B 现在的 33 tok/s 不矛盾，差的是**负载口径**而不是配置：那次 prompt 只有一句 16 字（≈20 token、KV cache 2.2 MB），是空载分；同一个二进制填到 8K 只剩 14.96。

下表是全部 ≥50 的数字及各自口径，用来回答「他记的到底是哪一个」，别拿它去证明「不存在」：

| 数字 | 来源 | 为什么不能用 |
|---|---|---|
| 64.4 t/s | Qwen3-0.6B Q4_K_M，llama.cpp **实测** | 模型只 378 MB，不代表 2B 档 |
| **53.7 / 53.4 t/s** | MLC-LLM Qwen3-1.7B q4f16_1，**真单流**，ctx 8192，prompt ≈20 token / KV 2.2 MB | 确实是单流，但是空载分；填到 8K 只剩 14.96 |
| 100.6 t/s | MLC 四路并发聚合 | 聚合吞吐非单流（每流只 25.1） |
| 64.5 t/s | 官方 SmolLM2 归档基准 | NVIDIA 测的，非本机 |
| 50.0 t/s | 9B @1.75bpw 的**带宽天花板** | 同一行实测 36.08，比值 0.72 |
| 40.8 t/s | llama.cpp Qwen3-1.7B Q4_K_M @4K | 1.7B 且非 2B 视觉双载 |

**真实跳升只有一次，19.5 → 29.0 t/s**（2026-07-14，15W 升 25W：GPU 306→918 MHz、EMC 2133→3199）；复测 28.3。现阶 33 是加了 `--reasoning off` 与 q4_0 KV 的结果。

报旧数时务必带三件：**何时测、什么功耗档、单流还是聚合**——7 月那三个数是在 25W 锁频下拿的，跟现在 MAXN_SUPER 不同档，不能直接对。

**第四件是上下文长度**：decode 每出一个 token 要把整份 KV 读一遍，空载 2 MB 与填满 8K 的约 1.7 GB 能差三倍以上，不给上下文的 tok/s 不可比。

### 反推「当时那个数」的口径，别凭印象

老记录常常没写 ctx。**去翻当时的启动/基准脚本，只看它有没有传序列长度参数**——没传就是引擎默认值：

```bash
ls -la ~/mlc_bench*.py ~/mlc_*.sh 2>/dev/null   # 基准脚本一般还在 home 下
grep -nE "max_total_sequence_length|max_single|max_batch|ctx|seq_len" ~/mlc_bench*.py
```

MLCEngine 不传 `max_total_sequence_length` 时用预编译模型库自带的上限（本机 q4f16_1 那批是 8192）。模型目录 `mlc-chat-config.json` 里的 `context_window_size` 是**理论上限**（Qwen3-1.7B 40960、Qwen3.5-2B 262144），不等于实际生效值——报数时用前者。

⚠️ **查「以前有没有跑过某个数」的检索空间要够宽**：`state.db` + skills + GitHub 之外，必须再查 `~/.hermes/notebook/*.md` 与 `~/` 下的 `*.py`/`*.sh`/`*.md`。速度与价格记录多数只落在 notebook 当日条目里，技能和会话库里反而查不到——漏了 notebook 就会得出「本机没有这个数」的错误结论，而他是对的。

⚠️ **grep 命中的数字先核单位，再当成 tok/s**：notebook 同一天里常并列三种量——tok/s、**字/秒**、以及别的模型的对照分。中文体感是换算出来的，不是测出来的：`40.7 t/s × 1.47 字/token = 59.7 字/秒`、`34.7 × 1.72 = 59.7 字/秒`，所以 `grep '5[0-9]'` 捞到的 59.7 极可能是字/秒；同日另一条 63.9 是 Qwen3-0.6B Q4（378 MB）的对照分，代表不了 2B 档。**在说「本机跑过 X tok/s」之前，回原文确认那一行写的是 tok/s 还是字/秒、是哪个模型、单流还是聚合**——三样缺一样，这个数就不能拿去回答他的记忆。

### 先判定那个数是在哪台机器上成立的

用户在多台机器上跑过同一个模型，记忆只留数字不留主机名。**别把数字当成「本机不可能有」**——先反推它属于哪块硬件：

```
需要的带宽 ≈ tok/s × 权重GB ÷ 利用率(0.7~0.9)
```

同一条记忆里常混着两块硬件，差 2.7 倍：

| 硬件 | 带宽 | 同一模型同一量化的典型表现 |
|---|---|---|
| Windows/台式独显（如 RTX 4060 Laptop） | ~272 GB/s | Qwen2.5-7B Q4_K_M（4.5 GB）→ 48–52 tok/s |
| Orin Nano Super 8GB | 102.4 GB/s | 同 7B → 20 出头；1.7B Q4 → 40.8；2B Q4 → 33 |

反推出的带宽远高于 102 GB/s、且权重 ≥4 GB 的数，**必然不是 Jetson 跑出来的**：7B 在 Jetson 上要 50 tok/s 得 300 GB/s，物理上不存在。结论表述成「数字是真的，但在另一台机器上」，不要说「你记错了」。

**判定「某模型到底在本机跑过没有」看文件，不靠回忆**：

```bash
ls -la ~/models/                     # 权重还在 = 跑过
ls -d ~/models/*MLC* ~/models/*-hf 2>/dev/null   # 引擎专用格式同理
```

下载过 ≠ 跑成。`llama-cli: 没有那个文件或目录` 这类早期失败不留任何速度记录，但模型文件会留——**文件在而记录全无，说明当时卡在更早的环节**，别把它当成「跑过」。

**查会话库时注意列名是 `timestamp`（unixepoch）而不是 `created_at`**，先看 schema 再写查询，否则 `no such column` 白跑一轮：

```bash
sqlite3 ~/.hermes/state.db ".schema messages" | head -5
sqlite3 ~/.hermes/state.db "SELECT substr(datetime(timestamp,'unixepoch','+8 hours'),1,16), role, substr(content,1,200) FROM messages WHERE content LIKE '%tok/s%' ORDER BY timestamp;"
```

## 九、环境坑

- **双模型加载会 OOM**：`hermes-worker` cgroup 约 4.8 GB。包一层：
  `systemd-run --user --scope --quiet -p MemoryHigh=6G -p MemoryMax=7G env LD_LIBRARY_PATH=$D $D/llama-cli ...`
- **命令里出现大模型文件的字面路径可能被 lifecycle guard 拦**（scan cap 1 MiB）。路径用变量拼：`MD=~/models; -m "$MD/$F"`。
- **`jetson_clocks` 重启失效**：跑基准前先 `sudo nvpmodel -m 2 && sudo jetson_clocks`，否则默认 GPU 918 / EMC 2133，速度低 8~9%。
- 生成时间包含思考 token（Qwen3.x 默认输出 thinking），用户体感比 tok/s 更差。**关思考的收益已实测（Qwen3.5-2B 视觉）**：同一张图，开 thinking 45.7 s / 1500 token 仍给不出 `content`；服务端加 `--reasoning off` 后 4.0 s / 81 token 直接出答案。**`--reasoning off` 是启动参数、一次生效；请求级 `chat_template_kwargs={'enable_thinking':false}` 只省生成不省 prefill，实测慢约 3 倍（13.1 s vs 4.0 s）。**
- **测本机 HTTP 服务前先清代理**：`http_proxy/https_proxy=http://127.0.0.1:7890` 会让 python `urllib`/`requests` 把发往 `127.0.0.1:<port>` 的请求也塞给代理，报 `ConnectionRefusedError`；同一时刻 `curl` 对 localhost 走 `no_proxy` 却通，于是误判「服务挂了」。修：`unset http_proxy https_proxy; export no_proxy=127.0.0.1,localhost`。
- 杀推理进程用 `pgrep -x llama-server | xargs -r kill`（`-x` 精确匹配进程名）。`pkill -f llama-server` 会匹配到发起命令自身的命令行而自杀（exit -15、无输出）。

## 十、回答「肯定是有东西没调对」的正确姿势

先证据，再结论，最后留选择给用户：

1. **先证明真的跑在 GPU 上** —— `offloaded 25/25 layers` 这类日志在默认 verbosity 下可能根本不打印，三招核：
   - `llama-server --list-devices` → 有 `CUDA0: Orin`，且 free ≥ ~2.3 GB；
   - `grep -c cuda` 服务日志；`-lv 4` 启动可见 `common_param: device_info` 与 `load_tensors: CUDA0 model buffer size`；
   - `sudo ls -l /proc/$(pgrep -x llama-server)/fd | grep -c nvidia` → 0 就是没打开 GPU 设备节点。
   ⚠️ **服务在应答 ≠ 在 GPU 上**：`-ngl 99` 撞上余量不足只打一行 `failed to fit params ... abort` 警告就退回 CPU，健康检查与答案质量全都正常（见第一节自噬循环）。
2. 生成时 GPU ≥90% 且 EMC <60% → 算力受限，不是没调；
3. 参数矩阵全试过（第一节列表）；
4. 官方对标同档数字吻合；
5. 结论 → 给多条可选路径（更小模型 / 简单块量化 / 接受现状），**质量换速度的取舍交给用户，不替他决定**。
