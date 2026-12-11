# MLC-LLM on Jetson Orin — 上下文上限、内存账、KV 量化能力

MLC 和 llama.cpp 是两套完全不同的东西，别把 llama.cpp 的经验套过来。

## 1. 有没有现成包：按通道查，不要凭记忆断言

- **jetson-ai-lab PyPI** 发过 mlc-llm wheel（`mlc_llm-<ver>-cp312-linux_aarch64.whl` + 配套 `tvm`），但**只有 jp6 通道**：`jp6/cu126`、`jp6/cu128`、`jp6/cu129`。
- JP6 机器上一条命令即可，**不用编译**：
  `pip install mlc-llm --index-url https://pypi.jetson-ai-lab.io/jp6/cu129`
- **JP7（L4T r39 / CUDA 13.x）没有通道**，只能源码编译。
- **jetson-containers 的 `packages/llm/mlc` 仍然存在**，别报「已下架」。

**验证方法**：以**根索引列出的通道列表**为准（`curl -sL https://pypi.jetson-ai-lab.io/ | grep -oE 'jp[0-9]+/?c?u?[0-9]*'`）。
对 `/jp7/` 这类不存在的路径做 HEAD/GET 会返回 **302**，那是前端 SPA 的 fallback，**不代表通道存在**。

> 断言「某包 404 / 已下架」之前先查一次索引。这类话说错了会被懂行的人当场抓住。

## 2. 两个隐藏的 8192 上下文限制（最耗时的坑）

默认跑起来永远卡在 `Request prompt has N tokens in total, larger than the model input length limit 8192.`
**两个独立原因，必须同时修掉**：

### 坑 A：不传 `model_lib` → 现场 JIT 重编

```python
MLCEngine(model=model_dir, device="cuda")            # ✗
MLCEngine(model=model_dir, device="cuda",
          model_lib=f"{model_dir}/model_lib.so")      # ✓
```

不传的后果：MLCEngine 在临时目录（`/tmp/tmpXXXX/lib.so`）**重新编译一份**，加载耗时从 ~10s 涨到 **150s+**，且那份用默认上下文 8192。
判据：日志里出现 `--output .../tmpXXXX/lib.so` 就是走了 JIT。

### 坑 B：`--overrides context_window_size` 只改 model_lib，不改运行时

`mlc_llm compile --overrides "context_window_size=32768"` 只把 32768 写进 model_lib 的 metadata，
**运行时上限来自 EngineConfig**，两个字段默认 `None`，C++ 引擎补成 **8192**：

```python
from mlc_llm.serve import EngineConfig
cfg = EngineConfig(max_total_sequence_length=32768,
                   max_single_sequence_length=32768)
engine = MLCEngine(model=model_dir, device="cuda",
                   model_lib=lib, engine_config=cfg)
```

机制：`serve/engine_base.py` 里 `self.max_input_sequence_length = min(max_single_sequence_length, max_total_sequence_length)`，
两者任一为 None 就被 C++ 补成 8192。

### 坑 C：`gpu_memory_utilization` 默认 0.85，小内存机器上预言分配就爆

前两个坑修完，下一个报错是 `cudaErrorMemoryAllocation`。MLC 用 `gpu_memory_utilization`（**默认 0.85**）反推最大 KV 容量再预分配，7.31 GiB 机器上要手动压下来，同时把并发钉成 1：

```python
cfg = EngineConfig(max_total_sequence_length=16384,
                   max_single_sequence_length=16384,
                   gpu_memory_utilization=0.5,   # 0.85 会 OOM
                   max_num_sequence=1)
```

日志会回显实际容量，拿来核对：`max batch size 1 is specified by user, max KV cache token capacity 16384 ... Estimated total single GPU memory usage: 5467 MB`。
注意 `prefill_chunk_size` 会自动钉在 2048，`max_num_sequence=1` 才能把 temporary buffer 压下来。

### 重编 model_lib

```bash
python -m mlc_llm compile <model_dir> \
  --overrides "context_window_size=32768" -o <model_dir>/model_lib-32k.so
```
32K 大约 **3m10s**。做完要保留旧 `model_lib.so`，别覆盖。

## 3. MLC **没有** KV cache 量化

查证结论（源码级，可复查）：

- 全库 `kv_cache_dtype` 只出现 3 次，全在 `model/model_preset.py` 的 `transformers.js_config` 里，值都是 `"float16"` —— 浏览器端兼容字段，不是压缩。
- `EngineConfig` 24 个字段里唯一相关的是 `kv_state_kind: Literal["kv_cache", "rnn_state"]`，作用是混合模型里区分 KV cache / RNN state，**与量化无关**。
- `op/attention.py` 把 flashinfer 路径卡在 `q.dtype == "float16"`，fp8/int4 KV 没有落点。
- GitHub issues 搜 `kv cache quantization` 为 0 条。

所以：**权重可以量化（`q4f16_1`，961 MB），KV 不行，固定 fp16。**
llama.cpp 的 `-ctk q8_0 -ctv q4_0` 在 MLC 里没有对应物，别类推。

### 上下文上限是「架构 × 运行时」两个独立乘子，先算再断定

断定「某模型放不下 N 上下文」之前，先算每 token KV 字节：

```
bytes/token = 2 (K和V) × n_layers × n_kv_heads × head_dim × bytes_per_element
              ÷ full_attention_interval        # 混合注意力模型必除，漏了高估 4 倍
```

同一块板、同一份权重，两个乘子相乘决定天花板：

| 引擎 | 模型 | KV/token | 能量化 KV | 实际跑通的最大上下文 |
|---|---|---|---|---|
| llama.cpp | 9B 混合注意力（`full_attention_interval=4`） | 32 KB | ✅ `-ctk q8_0` | **65536** @ 36.1 t/s |
| MLC | Qwen3-1.7B 稠密 | 112 KB | ❌ 无 | **8192** @ 15.0 t/s（32K OOM） |

**9B 能上 64K、1.7B 上不了 32K** —— 这不是「模型越大越能扛」，是两个因子各差一截：混注意力把 KV 砍到 1/4，运行时又能再砍一半。

由此推出一条常被弄错的关系：**权重量化不改变 KV**。
Qwen3-1.7B 从 ~3.4 GB fp16 压到 961 MB（`q4f16_1`，实打实 3.5 倍），KV 仍钉在 112 KB/token。
所以「它是个 4-bit 模型，长上下文应该便宜」是错的推理，看到这种说法直接否掉。

### 要改代码支持 KV 量化，改动点已定位

1. `python/mlc_llm/nn/kv_cache.py` — `dtype: str` 参数，下传 `mlc.create_paged_kv_cache_generic`
2. `python/mlc_llm/op/attention.py` — `q.dtype == "float16"` 那行是硬闸
3. `3rdparty/tvm/src/runtime/vm/paged_kv_cache.cc` — 存储/page 打包

真难点在第 3 条背后：attention kernel 必须懂 int4 KV（要么 matmul 前插一遍 dequant，速度崩；要么写 fused dequant+attention kernel）。量级是周级，且打不过 llama.cpp 已调好的实现。
在 MLC 上求长上下文不划算 —— 换 llama.cpp。

## 4. 内存账：用编译日志里的数，不要自己估

`mlc_llm compile` 自己会打印（直接喂给预算）：

```
Total memory usage without KV cache: 2254.16 MB
  (Parameters: 923.16 MB. Temporary buffer: 1331.00 MB)
KV cache size: 0.11 MB per token in the context window
Total memory usage with a 4K KV cache: 2702.16 MB
To reduce memory usage, tweak `prefill_chunk_size`, `context_window_size` and `sliding_window_size`
```

`0.11 MB/token = 112 KB/token`（fp16）＝ `2 × layers × kv_heads × head_dim × 2 bytes`。
Qwen3-1.7B：2 × 28 × 8 × 128 × 2 = 114,688 B ✓

**7.31 GiB 可用的预算表**：

| 上下文 | KV 占用 | 总需（+2254 MB） | 结论 |
|---|---|---|---|
| 4K | 451 MB | 2.7 GB | 轻松 |
| 8K | 902 MB | 3.2 GB | 轻松 |
| 32K | 3.7 GB | 7.3 GB | **实测 OOM** |
| 64K | 7.0 GB | 9.2 GB | **装不下** |

**上表的总需按 Temporary buffer = 1331 MB 算，那个数只在 8K 档成立**：把 `max_single/total_sequence_length` 抬到 16K，引擎自报的 temp buffer 涨到 **2680 MB**。所以 32K 的真实账是 `923 + 3729 + 2680 = 7332 MB`，而可用只有 7485 MB —— 中间只剩 153 MB，`CachedPagedKVCacheAuxDataManager` 一申请 aux buffer 就 OOM。**别信「5.7 GB 可行但紧」这种按小 buffer 估出来的结论，要拿引擎在目标档位自己打印的数字重算。**

三个能动的杠杆：`sliding_window_size`（只留最近 N token，footprint 固定，代价是丢远期记忆）、
`prefill_chunk_size`（直接决定 Temporary buffer 1331 MB 那一项）、`context_window_size`。
`sliding_window_size: -1` 表示关闭，KV 会随上下文线性涨。

## 5. 测长上下文的三个细节

1. **构造 prompt 要按实测比例校准**：英文 filler 按 3.6 字符/token 估，Qwen 分词器实际只出 **0.67 倍** token（目标 8192 → 实测 5492）。
   反过来乘 **5.4 字符/token** 才真喂到目标（目标 8192 → 实测 8238 ✓）。
   以 `usage.prompt_tokens` 为准回填比例，别相信字符数换算，否则测「32K」实际只喂了 22K。
4. **杀进程用精确 PID**：`pkill -f <脚本名>.py` 会匹配到自己那条 `bash -c` 命令行，把自己 SIGTERM 掉（表现为命令无输出、exit -15）。先 `pgrep -f ... | head` 取 PID 再 `kill <pid>`，或用不含脚本名的 pattern。
2. **必须 `systemd-run` 包住**：`systemd-run --user --scope -p MemoryHigh=6.5G -p MemoryMax=7G`，OOM 只杀 bench 不拖崩 gateway。
3. **prefill 时间是分钟级**：32K token 在 ~150 t/s 下要 3+ 分钟，前台调用的 timeout 给足或直接后台跑。

## 6. 定位：MLC 在 Orin 上值不值得用

- **长上下文** → 输。KV 不能量化，64K 装不下，32K 直接 OOM，8K decode **14.96**（独立两轮复现：14.98 / 14.96）。
- **短上下文算力效率** → 赢，但**只在空载成立**。Qwen3-1.7B q4f16_1 **53.7 vs llama.cpp Q4_K_M 40.8 t/s（+32%）** 这组数是拿 16 个字的 prompt（「请用中文写一段关于机器人的短文。」≈20 token，首字延迟 0.03s，KV 只有 2.2 MB）测出来的。**换成正经对话长度就反转**：同一份二进制 8K 只剩 14.96，对面 9B 在 64K 还有 36。原因此前写成「反量化不走 ALU」是错的，见 §7 的实测——恰恰是反量化把 ALU 吃满了。
- **并发吞吐** → 赢。4 路每流 25.1、聚合 100.6 t/s。
- **生态定位**：MLC 是**编译器**，不是推理引擎 —— 它的本事是「给一份 HF 模型 + 目标硬件，自动吐一份能跑的 kernel」。所以它赢在**铺量**，输在**某个平台被手写优化透之后**。
  - **官方当年为什么用它**：jetson-ai-lab 那张 Orin Nano Super 榜单（SmolLM2 64.5 / Llama 3.2 3B 43.07 / Phi 3.5 3B 38.1 / Llama 3.1 8B 19.14 / Gemma 2 9B 9.21）全部是 MLC + INT4 跑的，原文写 "download/build/run the models with MLC and INT4 quantization"。动机不是「最快」，是**批量自动化**：`mlc_llm convert_weight --quantization q4f16_1` 一条命令吃任何 HF 模型，7 个模型 × 多个功耗档一个脚本跑完；llama.cpp 那边要走 `convert_hf_to_gguf.py` + 挑量化类型 + 等上游支持新架构。
  - 🔴 **官方现在不用了**：那张 benchmark 页已归档到 `/archive/benchmarks.html`，顶部写着 "deprecated and no longer maintained"；新站 Jetson AI Lab 2.0 的 Models 页全文搜 "MLC" **0 次**，推荐的是 llama.cpp。**别拿官方榜单当「MLC 还在一线」的证据 —— 那是 2024 年的快照。**
  - 🔴 **浏览器端也不是它的**：WebLLM 的 npm 周下载 7.3 万，`@huggingface/transformers` 234 万（32 倍），`node-llama-cpp` 15 万。浏览器跑模型这个方向不是玩具（Chrome 147+ 起静默下发 ~4 GB Gemini Nano），但赢的是 ONNX Runtime Web 那条线，不是 TVM。**「MLC 的主场在浏览器」这句话不能当兜底理由用。**
  - ✅ **正确用法：当尺子**。拿到新模型想知道「它在 Orin 上大概多少 tok/s」，MLC 一条命令出结果，不用等 GGUF 转档、不用等上游加支持 —— 这是它唯一真正省时间的地方。**量完就换回 llama.cpp 做生产。**

## 7. 「为什么跑不满」——用 tegrastats 分类，别猜

报速度之前先分类。`sudo tegrastats --interval 500` 起后台采全程，读 `GR3D_FREQ`（GPU 算力）与 `EMC_FREQ`（内存带宽）：

| 特征 | 结论 | 能做什么 |
|---|---|---|
| GR3D ≥90% 且 EMC <30% | **算力受限**，且带宽闲着 = kernel 在做低效 ALU | 调参无用，只能换 kernel/量化格式 |
| GR3D <70% 且 EMC ≥75% | **带宽受限**（正常的大模型 decode） | 提高压缩比、减 KV，已接近天花板 |
| 两者都低 | launch / 调度开销 | 加 batch、合并小 kernel |

同机实测两端（sm_87、EMC 解锁 3199、`cudaMemcpy` 上限 98 GB/s）：

- **MLC Qwen3-1.7B q4f16_1 @8K**：GR3D 平均 **92.8%**、峰值 99%；EMC 平均 **8.8%**、峰值 28%；功耗 13.1 W（空载 6.4 W）；decode 14.96。→ 算力受限，`q4f16_1` 的显式反量化把 ALU 吃满，带宽几乎没动。
- **llama.cpp 三值 9B @64K**：36 t/s × 2.1 GB KV = **75.6 GB/s ≈ 77%** 带宽 → 带宽受限，36 就是这台机器的物理天花板。

快速判据（不用仪器也能算）：`decode t/s × 每 token 要读的字节 = GB/s`，对 98 GB/s 一把就有答案。MLC 8K 是 `15 × 1.86 GB ≈ 28 GB/s`，它根本没在等内存——所以「MLC 跑不满」的准确说法是：**GPU 跑满了，但算力花在把数据摆成能算的样子上。**

推论：上下文越长，attention 在总计算里的占比越高，而 TVM 的 attention kernel 正是最弱环节——这就是短上下文还行、8K 就崩的机制。

## 8. OOM 时别追 NvMap / CMA

定位到位的那一行长这样，抓到它才算数：

```
CachedPagedKVCacheAuxDataManager::CachedPagedKVCacheAuxDataManager(...)
  → CUDADeviceAPI::AllocDataSpace → cudaMalloc(&ret, nbytes)
RuntimeError: cudaErrorMemoryAllocation (2): out of memory
```

同屏会刷一堆 `NvMapMemAllocInternalTagged failed: error 12` + `Failed ioctlCmd`——**那是伴生噪声，不是根因**，照着它去改 `cma=` 会白折腾一轮。本机实测 `cudaMallocManaged` 与 `cudaHostAlloc` 一次要 4 GB 都能过，`CmaTotal` 只有 256 MB 也照样过：**CMA 与 CUDA 分配无关。**
另外 OOM 后 Python 侧只有子线程抛异常，主线程会挂着不退，`ps` 看着还在跑——判死只看日志里有没有 `cudaErrorMemoryAllocation`，别等它自己结束。

## 9. 跨来源比 tok/s 之前，先确认是同一个模型

🔴 **不同模型的 tok/s 不能直接对差** —— 先查 `vocab_size`，它单独就能造出 15-20% 的差距。
机制：decode 每生成一个 token 都要把 lm_head 的 `vocab × hidden` 矩阵过一遍 GEMM；
`tie_word_embeddings: True` 只省**内存**（与 embedding 共享），**省不了这份计算**。

| 模型（同为 ~1.7B） | vocab_size | lm_head 参数量 | 占 1.7B 比例 |
|---|---|---|---|
| SmolLM2-1.7B（官方榜单跑的这个） | 49,152 | 1.01 亿 | 5.9% |
| Qwen3-1.7B（本机测的这个） | 151,936 | 3.11 亿 | 18.3% |

实测：官方 SmolLM2 在 Orin Nano Super 上 **64.5 t/s**，本机 Qwen3 空载 **53.7 t/s**，差 17% ——
**基本就是词表税**，不是 MLC 装错、也不是功耗模式（本机已确认在 `MAXN_SUPER` / 25W，`nvpmodel -q` 可查）。

**报速度的规矩**：一次给全「模型 + 量化格式 + 上下文长度 + prompt token 数 + 硬件功耗档」五项。
少任何一项，这个数就只能内部自比，不能拿去跟别人的榜单对。

---

一句话：内存够、上下文短、要并发 → MLC；7-8 GiB 上要长上下文 → llama.cpp。
要**生产**任何一条 → llama.cpp；要**快速判断新模型能不能跑** → MLC 当尺子。
