# dflash 投机解码 on Jetson Orin（实测 4.1× 提速）

Orin Nano 8G 上唯一一套把 3B 级模型从 11 t/s 抬到 40+ 的方法。核心不是「加个草稿模型」，
而是**用目标模型自己的中间层特征喂出来的 block-diffusion 草稿模型**（架构名 `dflash`）。

## 一、为什么通用草稿模型在这台机器上必亏、dflash 却能赚

| | `draft-simple`（Qwen3-0.6B 草稿 1.7B） | **`draft-dflash`（官方配套 Dflash2）** |
|---|---|---|
| 草稿依据 | 自己的参数独立预测下一个 token | **目标模型第 1/10/22/32/40 层的 hidden state**（`ctx_other`） |
| 实测 | 40.7 → 24.2 t/s（变慢） | 11.3 → **46.04 t/s** |
| 失败/成功机制 | 单流时 GPU 已 94% 占用，草稿算力从主模型身上抢 | 草稿只 5 层，猜的是「这个目标模型会输出什么」，接受深度够高 |

判据：草稿模型能否访问目标模型的中间层特征 —— 能，才可能赚；不能，在算力饱和设备上必亏。

llama.cpp v1.0.0 内置支持，不用打补丁：
```bash
grep -n 'LLM_ARCH_DFLASH' ~/llama-cpp-v1/src/llama-arch.cpp   # → { LLM_ARCH_DFLASH, "dflash" }
```
`-md` 给上草稿即自动识别，日志出现：
```
common_specu: auto-detected speculative type 'draft-dflash' from the draft model metadata
```
`failed to initialize the context: dflash requires ctx_other to be set (this warning is normal during memory fitting)`
**这行 E 级日志是正常的**，属 memory fitting 阶段预期报错；服务随后会正常起来。别被它误导去改参数。

## 二、完整可用配置

```bash
llama-server \
  -m  /home/orin/models/Nanbeige-Q4_K_S.gguf \
  -md /home/orin/models/Nanbeige-Dflash2-Q4_K_M.gguf \
  --spec-draft-n-max 7 \
  --spec-draft-p-min 0.20 \
  --reasoning-budget 0 \
  -ngld 99 \
  -ngl 99 -c 4096 --cache-type-k q4_0 --cache-type-v q4_0 -t 6 -fa on \
  --host 127.0.0.1 --port 18099
```

体积账：主 2.50 GB + 草稿 0.51 GB = **3.01 GB**；主 2.79 + 草稿 0.51 = 3.30 GB。
两个加起来仍在 8 GB 板安全区内，但**不能与任何视觉服务并存**（两边各吃 3 GB+）。

草稿量化选 **Q4_K_M（0.51 GB）**，别选大的：Q8_0（0.93 GB）实测 22.39 t/s，
比 Q4_K_M 的 25.24 更慢 —— 草稿每轮都要全读，体积涨 82% 的代价，接受率提升补不回来。
草稿 KV 长度不用配，block size 8（1 anchor + 7 draft）已经编在模型里。

## 三、三个真正有效的旋钮（按贡献排序）

### 1. `--reasoning-budget 0` —— 关 thinking，贡献最大（+22%）

关掉后五场景平均 **37.84 → 46.04 t/s**，数学/JSON 的接受率直接翻倍（47.9%→72.4%、39.9%→74.8%）。
机制：thinking 那段英文推理本身高度发散，草稿模型几乎猜不中，等于每轮白读一次 3 GB 权重。

| 场景 | 开 thinking | 关 thinking |
|---|---|---|
| JSON 输出 | 41.70 | **71.85** |
| 数学推理 | 49.64 | **70.25** |
| 代码生成 | 39.52 | 39.40（持平） |
| 英文问答 | 28.35 | 29.16（持平） |
| 中文闲聊 | 30.00 | 19.56 ← **反而变慢** |

**反直觉处**：闲聊关 thinking 会更慢（内容本身就不可预测，有思考过程反而好猜）。
所以别写死：技术活（代码/数学/JSON/结构化抽取）关，闲聊开。

⚠️ `--reasoning-format none` **不是**关 thinking 的开关，它只是不提取标签，
`<think>` 原样留在 `content` 里。要真关是 `--reasoning-budget 0`（老版本参数名 `--reasoning off`）。

### 2. `--spec-draft-p-min` —— 提高草稿置信门槛，全局最优 0.20（+8%）

按场景扫出来的全局最优是 **0.20**。要注意**接受率越高≠越快**：

| p-min | math | code | chat | 三场景平均 |
|---|---|---|---|---|
| 0（默认） | 39.48 | 36.84 | 26.70 | 34.34 |
| **0.20** | **44.69** | **37.07** | **29.29** | **37.02** |
| 0.25 | 44.51 | 37.21 | 28.61 | 36.78 |
| 0.35 | 47.79（接受率 71%） | 29.54 ← 崩 | 25.69 | 34.34 |
| 0.45 | 35.87 | 27.48 | 21.90 | 28.42 |

p-min 拉到 0.35 时 math 接受率飙到 71% 但 code 崩到 29.5 —— 草稿太保守，生成的 token 数不够。
**看接受率会判错方向，必须看 t/s。**

### 3. 主模型换更小的同族量化（+12%）

官方 Q4_K_M 2.79 GB → 第三方 Q4_K_S 2.50 GB，33.72 → 37.84 t/s。
详见 SKILL.md 「一旦开了投机解码，上面的量化排序整个翻过来」。

### `--spec-draft-n-max`：7 已饱和，不用扫

3/5/7/10/14 全扫过，7 与 10、14 完全同结果（40.22 vs 39.56 vs 39.55）。
官方 block size 就是 8，给更大值无意义；给小值（4/5/6）反而掉到 32–35。

## 四、已证无效，别再试

| 参数 | 结果 |
|---|---|
| `-fa on` | 38.20，与不开的 38.16 无差（decode 是带宽瓶颈，不是 attention 计算） |
| `-c 2048` / `-c 1024` | 38.29 / 38.22，与 4096 无差 |
| KV `q8_0` | 起不来或同值，q4_0 已足够 |
| IQ4_XS | 37.67，imatrix 救不了 IQ 系列 kernel 效率 |
| 草稿 Q8_0 | 22.39，比 Q4_K_M 慢 |

## 五、环境陷阱

### Hermes 后台进程会被 cgroup 杀（3.3 GB 级服务必中）

`terminal(background=true)` 起 llama-server 会被塞进 `hermes-worker-proc_*.scope`，
在 anon-rss 3.34 GB 时被 OOM killer 干掉，日志停在 "loading draft model" 且无后续：
```
kernel: Memory cgroup out of memory: Killed process (llama-server) anon-rss:3422600kB
       oom_memcg=/user.slice/.../hermes-worker-proc_*.scope
```
**不是模型太大、不是 ctx_other 的锅。** 绕法：
```bash
systemd-run --user --unit=nanbeige-spec --collect \
  -p MemoryHigh=6500M -p MemoryMax=7300M \
  --working-directory=/home/orin/models \
  /home/orin/llama-cpp-v1/build/bin/llama-server <args>
```
务必带 `--collect`，否则 unit 反复失败会卡在 failed 状态挡下次启动；重启前先 `systemctl --user reset-failed`。

### `--mlock` 在这台机器上锁不住大模型

`ulimit -l` 实测 **958128 KB ≈ 936 MB**，锁不住 3 GB 级模型。加了 `--mlock` 的服务容易起不来，
且这是内核默认值、不建议改。要防 swap 颠簸，改用 `sudo jetson_clocks` + 跑前 `drop_caches`。

### 功耗档位不是变量

`nvpmodel -q` = MAXN_SUPER、GPU 1020 MHz、CPU 全核 1728 MHz、EMC 3199 MHz（102.4 GB/s）
已经是满格；再跑 `jetson_clocks` 频率不变（只保证不被降）。
**用户问「开 super 试试」时先查这三项，然后直接告诉他：早就拉满了，瓶颈不在档位。**

## 六、内容类型 × 速度（同一套配置，temperature 0，max_tokens 256）

| 场景 | 关 thinking | 接受率 |
|---|---|---|
| JSON 输出 | **71.85** | 74.8% |
| 数学推理 | **70.25** | 72.4% |
| 代码生成 | 39.40 | 35.4% |
| 英文问答 | 29.16 | 23.4% |
| 中文闲聊 | 19.56 | 11.7% |

**报速度必须带场景类型。**单说「这个模型 46 t/s」是误导 —— 同一配置在闲聊场景只有 19.6。

## 七、这套配置下的 agent 能力（实测判据）

用 dflash 配置跑 6 项工具调用 + 4 项多步循环（探针写法见 `scripts/probe-agent-capability.py`）：

| 维度 | 结果 |
|---|---|
| 工具调用格式合法率 | **6/6**（schema 校验：必填项、enum、多余字段全过） |
| 参数正确率 | **6/6** |
| 工具选择正确率 | 5/6（多步串行任务只走了第一步） |
| 真实 agent 循环多步完成率 | **4/4**（两步串行、先算再答、报错换路、三步组合） |
| 工具报错后改路 | ✅ 读不到就换下一个路径，不重试不卡死 |

**但数值转述会错**：让它报 7006652 的末四位，答「652」（实际 6652），还额外编一段说明解释。
结论：**流程决策可放手，数值/状态判断必须外部代码校验，不接受它的自我汇报。**

## 八、启动器与复现脚本

固化脚本在 `~/bin/nanbeige`（up / down / status / bench 四个子命令），技能内副本 `scripts/nanbeige-launcher.sh`。
写新启动器时照这个骨架：`systemd-run --user --unit=X --collect` 起服务 → 循环 curl `/health`
等 `ok`（约 20–25 s）→ 打印访问地址；stop 时连带 `reset-failed`。

本节的四个数都能用技能自带脚本复现，换模型时直接跑一遍做横向对比：

| 脚本 | 出什么数 |
|---|---|
| `scripts/spec-bench-by-content.py` | 按内容类型（JSON/数学/代码/英文/闲聊）分别测 decode t/s 与接受率，就是第六节那张表的来源 |
| `scripts/agent-tool-probe.py` | 工具调用：schema 合法性、参数正确性、该调不该调、多轮闭环 |
| `scripts/agent-loop-probe.py` | 真实 agent 循环：多步任务能否自己走完、工具报错后能否改路 |
| `scripts/probe-agent-capability.py` | 十项分关总测（tools / closedloop / analysis），判「能不能当执行端」 |

跑之前先 `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY` 并 `export no_proxy="127.0.0.1,localhost"`，
否则本机 18099 会被 7890 代理劫走。
