# Long-context memory budget on Jetson Orin (UMA)

## When to use this

Any question of the form "can `-c N` run on this board", "why is RAM full at 256K",
"how much does q4 KV actually save", "how many tokens of context do I have left".
Answer with a measured decomposition, not a formula.

## The three-term model

```
RSS(n_ctx) ≈ weights + KV_slope × n_ctx + fixed_overhead
```

Measured on Orin 8 GB, `Ternary-Bonsai-2-9B-PTQ1_0` (1.85 GiB), `q4_0` KV, `-np 1`,
`-ngl 99 -t 6 -fa on`, `--no-warmup`:

| `-c` | VmRSS |
|---|---|
| 8 192 | 2 676 MB |
| 65 536 | 3 300 MB |
| 131 072 | 3 999 MB |
| 262 144 | 5 393 MB |

Increments are 624 / 699 / 1 394 MB for +56K / +64K / +128K tokens → **10.6–10.9 KB per
token**, linear across the whole range. At 256K: weights 1 905 + KV ~2 743 + fixed ~690
= 5 335 MB (measured 5 393; the gap is run-to-run noise in mmap'd pages).

`fixed_overhead` is **~690–770 MB** and does not move with context: CUDA context, compute
buffer, output-layer buffer, and mapped weight pages. Establish it once by running the
smallest context you care about, then reuse it for every prediction.

The board reports 7 485 MB total but ~1.8 GB is already gone to agent processes, desktop,
kernel and page cache. What a *model* can get is not a board constant — read
"How much memory a model can actually get" below before quoting any figure.

## Measure the slope; do not trust the KV formula

The naive formula (n_layer × 2 × n_kv_head × head_dim × bytes × n_ctx) has misled on this
board twice:

- **Hybrid attention** — `full_attention_interval = 4` means only 8 of 32 layers keep a
  full KV; the other 24 use a fixed sliding window. The dense formula overestimates ~4×.
- **Quantized KV does not compress by its nominal ratio** — `q4_0` stores 4 bits plus one
  fp16 scale per 32 values = **4.5 bits/value**, so the real ratio is 16 ÷ 4.5 = **3.56×**,
  not 4×. Budget **10.7 KB/token for `q4_0`** and **38 KB/token for fp16**. The layer-count
  arithmetic says 32 KB/token for fp16 and runs ~19% low (allocation granularity and
  per-layer padding). Applying the textbook 4× at 64K yields ~520 MB when the real figure
  is ~710 MB — a 35% underestimate that reads as authoritative because it looks like maths.

Recipe:

1. Identical weights, identical `-ctk/-ctv`, identical `-np`; vary only `-c`.
2. Bring the server up at 8K → 64K → 128K → 256K in turn.
3. `grep VmRSS /proc/$(pgrep -x llama-server | head -1)/status` at each stop.
4. Difference consecutive points to get KB/token.

If the increments are **not** roughly equal, some layers are sliding-window and you must
measure at the exact length you intend to run — extrapolation is invalid.

## KV 类型选哪一挡：显存 vs 深处 decode，f8_e4m3 在 sm_87 上被支配

`-ctk/-ctv` 四挡在 128K 上下文实测（Qwen3.5-2B-Q4_K_M，**只有 6 个全注意力层**，`-fa on -ngl 99`，
`-v` 读 `llama_kv_cache: size`；tg 用 `llama-bench` 的 `-d` 把 KV 填到指定深度）：

| KV 类型 | 128K KV 占用 | 相对 f16 | tg @ d0 | tg @ d16384 | tg @ d65536 |
|---|---|---|---|---|---|
| f16 | 1 536 MiB | 1.00× | 35.30 | 32.91 | 27.28 |
| q8_0 | 816 MiB | 0.53× | 35.18 | — | 22.03 |
| f8_e4m3 | 768 MiB | 0.50× | 35.13 | 28.03 | **17.35** |
| q4_0 | 432 MiB | 0.28× | 35.18 | — | 20.75 |

- **短上下文（d≈0）四挡速度一样**，差别只随深度放大 —— 选型只在长上下文才有意义，别用 8K 的数下结论。
- **`f8_e4m3` 在这块板子上是被支配的**：只比 `q8_0` 少 6% 显存，decode 却慢 27%（17.35 vs 22.03）。
  机制：FP8 的矩阵指令 sm_90 起才原生，sm_87 走模拟路径，而 `q8_0` 有优化过的量化点积 kernel。
  要省显存给 `q8_0`，要极限省给 `q4_0`；除非跑在 sm_90+，别默认开 FP8。
- **压缩比再次复现**：1 536 ÷ 432 = **3.56×** 对应 `q4_0` 的 4.5 bit/value；
  `q8_0` 名义 2×、实测 1536 ÷ 816 = **1.88×**（每 32 值多一个 fp16 scale）。

### “decode 不随上下文退化”只在同一 KV 类型内成立

下面那组 “prefill 退化、decode 平” 是固定 `q4_0` 只改 `-c` 得到的。跨 KV 类型比，量化 KV 在深处**会**拖慢
decode（同深度 f16 27.28 → q4_0 20.75，−24%），因为 attention 每步都要反量化。两条结论要分轴说：

- `-c` 变大 → decode 平、prefill 掉
- KV 类型变省 → 显存按比例掉、**深处 decode 也掉**

测法：

```bash
./build/bin/llama-bench -m MODEL -ctk q8_0 -ctv q8_0 -fa on -ngl 99 -p 0 -n 64 -d 65536 -r 1
```

`-p 0` 跳过 prefill 计时、只测 decode；≥64K 一档要几分钟，后台跑并 `-r 1`。

## `-np` reserves `n_ctx` per slot — the biggest lever, not KV quantization

`llama-server` defaults to `-np 4`, and each slot reserves the full `n_ctx`:

```
init: n_slots = 4, n_ctx_slot = 262144, kv_unified = 'true'
```

Consequences at 256K: 16.53 t/s instead of 36.08, and the **second** request OOM-kills the
process (`Failed with result 'oom-kill'`). Fix the slot count before considering KV
quantization — `-np 1` recovered both speed and headroom while the KV type stayed `q4_0`.

Symptom to recognise: a config that loads, answers the first request fine, then dies.

## Steady state is not the peak

Prefill allocates a transient buffer independent of the resident KV. 64K prefill peaks at
**6 914 / 7 485 MB** (83 MB free) and only then settles to 2 775 MB. A config whose steady
state "fits" can therefore OOM the moment a real long prompt arrives.

Budget against the **prefill peak**, and wrap the server in a cgroup so a spike yields a
clean kill instead of taking down the agent host.

### The cgroup limit only protects you if it can fire first

`MemoryHigh=6.2G MemoryMax=6.8G` on a board whose real supply is ~4.7 GB for the model is a
no-op guard: the kernel runs out before the cgroup ever hits its limit, so the OOM that lands
is **system-wide**. Confirm which one you got:

```bash
sudo dmesg -T | grep -A3 'Out of memory'
# oom-kill:constraint=CONSTRAINT_NONE ... global_oom   <- cgroup did not fire
# oom-kill:constraint=CONSTRAINT_MEMCG                <- cgroup fired, clean
```

With `global_oom` the victim is chosen by `oom_score`, not by you — it can be the agent host
rather than the model. **Set `MemoryMax` below what the board can actually supply** (e.g.
`-p MemoryHigh=4.5G -p MemoryMax=5.2G` for a 64K server) if you want the model to be the one
that dies. A limit larger than ambient memory is documentation, not protection.

### 128K is not "headroom", it is the edge

Resident 4.06 GB at 128K looked safe against 1 495 MB available. It is not: the transient
prefill buffer scales with the prompt, and a **~3.5K-token prompt** (a 9.2 KB markdown file)
pushed `anon-rss` to 4.59 GB and got globally OOM-killed 14 h into a healthy run. Nothing
was leaking — steady state was exactly as measured.

Consequence for answer style: **do not advertise 128K as the comfortable working size.**
Size context to the prompt you actually expect and say why:

| Workload | Prompt size | Right `-c` |
|---|---|---|
| single question, tool call | < 2K tokens | 8K–32K |
| **document editing / proofreading** | 9 KB doc ≈ **3 462 tokens** | **65 536** (resident 3.4 GB, 2.8 GB available) |
| whole-repo or long-agent sessions | 21–30K tokens | 65 536 |
| text that genuinely needs > 64K | — | 128K with the model cgroup capped below ambient |

256K stays a short demonstration (39–210 MB left). Document-sized work needs 64K; 128K buys
nothing there and costs the entire safety margin.

## Prefill degrades with context; decode does not

`llama-bench` on the same model, `q4_0` KV:

| context | prefill t/s | decode t/s |
|---|---|---|
| 8 192 | 367.23 | 36.59 |
| 32 768 | 334.09 | 36.20 |
| 65 536 | 300.56 | 36.10 |
| 131 072 | **214.24** | **35.97** |

Decode is flat (bound by the per-token weight stream). Prefill drops 29% by 128K. What the
user feels is therefore **time to first token**: 64K ÷ 300.56 ≈ 218 s, 128K ÷ 214.24 ≈
**612 s** (~10 min). Optimising generation helps none of that; only shorter prompts or a
smaller context budget do.

## `llama-bench` invocation details that waste runs

- There is **no `-c` flag**. Context comes from `-p` (prefill tokens) and `-n` (decode tokens).
  `-p 131072 -n 64` is how you express "128K context".
- `-fa 1` is **rejected**; only `on|off|auto` is accepted.
- Each ≥64K rep takes minutes of wall clock: use `-r 1` and accept single-rep numbers
  (spread is ±0.1). Run it in the background and expect ~20 min for a 128K rep.

## Launcher scripts: verify the documented invocation took effect

When a start script reads `${BONSAI_CTX:-131072}` but the README documents
`CTX=262144 ./start.sh`, the bare `CTX=` is silently ignored and the default starts. Confirm
the **value**, not the exit code:

```bash
curl -s http://127.0.0.1:8099/props | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["default_generation_settings"]["n_ctx"], d["total_slots"])'
```

Accept both spellings in the script (`"${BONSAI_CTX:-${CTX:-131072}}"`) so documentation
and implementation cannot drift, and re-check `n_ctx` / `total_slots` after every config
change.

## 能不能把权重或 KV 挪到 SSD，换更多上下文

用户看到「某项目把 KV cache 放 SSD、每 GB 成本 1.25 美元」这类新闻后，会顺着问「那权重为什么不能放」。**先算带宽，再谈访问模式**，别顺着类比答。

```
权重：decode 每 token 全量读一遍 → 需要带宽 ≈ tok_per_s × 权重GB
  2B Q4 1.2 GB @ 33 tok/s → 40 GB/s
  本机 M.2 NVMe：裸设备 1.7 GB/s、文件级 470–670 MB/s（见 orin-nano-super-io-capability.md）
  → 顺序读一遍 ~700 ms/token，落回 1–2 tok/s；换 PCIe 4.0 x4 消费级（~7 GB/s）也只到 5–6 tok/s
```

四条判定，缺一条就不成立：

1. **每 token 读多少**：权重全量、且所有请求共享同一份；KV 只读当前序列自己那一段，多会话时能并行摊薄。
2. **能不能晚到**：权重是 matmul 输入，必须同步就位；KV 可异步预取，算第 N 层时第 N+1 层的还在路上。
3. **总量对比**：长上下文多会话时 KV 总量可到 TB 级、权重只有几十 GB —— 把大的那份外置才省成本；反过来是把 1.25 美元/GB 的介质用在必须几十 GB/s 的地方。
4. **能不能压**：权重可离线量化到 2–4 bit；KV 运行时生成、没有校准机会，fp16 每 token 固定成本压不下去（2B 视觉模型约 112 KB/token）。

已知的权重外置尝试都停在「能用但慢」：`llama.cpp -mmap` 内存不足时靠它不 OOM、速度掉到个位 tok/s；Apple 的 LLM-in-a-flash 在 DRAM 只够一半权重时跑到 4–5 tok/s（比全驻留慢约 20×）。**MoE 是唯一例外**：每 token 只激活少数专家，权重访问从「全量顺序」变成「稀疏随机」，才和外置介质的脾气对上。

判「本机能不能跑某个 SSD 外置方案」核这三项，不核型号名（以 `MiniMax-AI/MFlashKV` 为例）：

- 编译/运行要求 **x86-64 + Hopper 及以上（SM90）+ RoCEv2 网卡 + DOCA GPUNetIO / GPUDirect RDMA**；本机 aarch64 + SM87 + 无 RoCE，三项全不满足。
- 它靠内核模块**接管整个 NVMe 控制器**（卸文件系统、关 swap、原生 nvme 驱动 unbound），按 4 KiB 块读写，**写入会覆盖块、可能连分区表一起毁** —— 板上只有一块系统盘时绝对不要碰。

## How much memory a model can actually get

There is no fixed `cudaMalloc` ceiling on a UMA board. The same unchanged probe gave
different answers at different ambient memory levels on the same machine:

| Environment | `MemAvailable` | Single contiguous | Cumulative (768 MB chunks) |
|---|---|---|---|
| server + searxng stopped | 4 739 MB | 4 608 MB | **5 376 MB** (7 chunks) |
| server stopped only | 4 593 MB | 4 384 MB | 4 608 MB (6 chunks) |
| inside an agent cgroup (3.65 GiB cap) | — | 4 320 MB | 5 250 MB |

Two rules:

- **Single contiguous ≈ `MemAvailable` − 200 MB** (driver + fragmentation overhead), i.e.
  ~4.3–4.5 GB in practice on an 8 GB board.
- **Cumulative is quantised by the chunk size.** Allocating in 768 MB blocks, the result
  jumps a whole chunk at a time (4 608 → 5 376). It is a step function of ambient memory,
  not a smooth curve — so a measurement taken 140 MB short is not off by 140 MB, it is off
  by a full chunk.

Consequences when answering "how much can a model use":

- **Never quote a ceiling without its `MemAvailable`.** A number measured once becomes wrong
  the next time something else is resident. Quote the measurement condition with the value.
- **Free space first, then measure.** Stop the inference server (and any other heavy user
  service such as the search backend) before quoting; each stopped process moves the answer
  by its own RSS. Report the state you measured in, not an abstract maximum.
- **llama.cpp allocates per-tensor**, so the cumulative figure governs whether a GGUF loads;
  the single-contiguous figure governs anything wanting one big block (a large single
  tensor, an mmap'd file, a vision projector).
- **Chunking buys ~17%, never "all of it".** ~1.9 GiB of managed memory stays out of CUDA's
  reach however the request is sliced.
- **Distinguish "running now" from "reachable".** With a 128K server resident the honest
  answer is the leftover (~1.6 GB); the usable maximum (~5.3 GB) requires stopping it first.
  Give both, labelled, or the user will try to load a second model and hit OOM.

27B-class sizing is a good sanity check: 5 671 MB of `PTQ1_0` weights against a best-case
5 376 MB cumulative ceiling is short by ~295 MB, and by ~1 063 MB on a run that only reaches
4 608 MB. The verdict — does not fit, before any KV cache — is stable; the *size of the gap*
is not, so never present it as a fixed number.

### cgroup contamination when measuring ceilings

Any memory probe launched through an agent's background wrapper inherits
`hermes-worker-proc_*.scope` (`memory.max` ≈ 3.65 GiB) and reports a **smaller, wrong**
allocation ceiling. Re-run under `systemd-run --scope -p MemoryMax=infinity` for real
numbers (see `scripts/cuda-malloc-ceiling.cu`). Same rule for `llama-server`: launch it via
`systemd-run --user --unit=...`, never a bare background shell.
