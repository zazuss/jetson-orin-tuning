# 在 Jetson Orin 上给 llama.cpp 编 CUDA

## 什么时候需要

- 原版/分支的官方 release 只发 CPU 包（`-bin-ubuntu-arm64` 之类），要 GPU 就只能自己编
- 模型报 `unknown type`：私有量化格式（如三元 `PTQ1_0` = ggml id 143、`PQ2_0` = id 142，group-128 + Hadamard 旋转基）只有对应 fork 认识，上游不认识
- 判断依据：`grep -rn 'PTQ1_0' ggml/src/ggml-cuda/ | wc -l` 有命中 = CUDA 后端支持；CMake 目录里出现 `test-ptq1_0-cuda-dot`、`test-pq2-row-shapes` 之类专用测试 = 进一步确证。**先查这个再花一小时编译**

## 编译

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
      -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j4
```

- 架构固定 **87**（Orin 全系 sm_87），别用 `native` 也别漏
- `-j4` 不是 `-j6`：nvcc + cc1plus 峰值能吃掉 5 GB，7.3 GiB 机器上开满必炸
- 进度看 `find build -name '*.o' | wc -l`（全程约 619 个）和 `pgrep -c nvcc`
- **成功的标志是 `build/bin/libggml-cuda.so.0.21.0`（约 70 MB）**，不是 `llama-cli` 出现——CLI 在 CUDA 后端链接前就已经生成

验证设备：

```bash
LD_LIBRARY_PATH=$PWD/build/bin ./build/bin/llama-cli --list-devices
# → CUDA0: Orin (7485 MiB, 5288 MiB free)
```

`--version` 显示 `build 0, commit unknown` 是正常的（源码包没有 .git 目录）。

## 跑起来：四个会让人误判成「卡死」的坑

1. **不加 `-st / --single-turn` 会进交互 chat**。它打印一串 `>` 等 stdin，看起来像挂住，其实在等输入。跑一次性测试必须加 `-st`，或至少 `</dev/null`。
2. **必须钉死 `-c`**。不钉时它按模型的**原生**上限分配 KV（先读 GGUF 的 `context_length`，本例是 262144），9B 模型直接顶到 RSS 5.2 GB 然后被内核 OOM 杀掉。**不要把这个现象记成「32K 就要 5 GB」**——按 262144 × 13.5 KB/token ≈ 3.5 GB KV 才对得上账，同一个模型 64K 上下文稳态只要 2.78 GB（见下节扫描表）。读 metadata 再定 `-c`，测速度用 `-c 512` 足够。
3. **`LD_LIBRARY_PATH` 必须指向 `build/bin`**，否则加载不到 `libggml-cuda.so`，静默退回 CPU（速度差十几倍，且不报错）。
4. **输出别接 `| tail -N`**。tail 会缓冲到进程退出才吐，中途看不到任何东西，无法区分「在算」和「挂了」。重定向到文件再读：
   ```bash
   ... > /tmp/gen.log 2>&1; tail -35 /tmp/gen.log
   ```

断在算还是死了：`ps -eo pid,rss,etime,stat --sort=-rss | head` 里 `Rl` + RSS 数 GB = 在跑。

fork 的参数集和上游不完全一样（可能没有 `-no-cnv`、`--print-model-info`）。报 `invalid argument` 就先 `--help | grep -iE "single|cnv|context|prompt"`，不要按上游记忆硬套。

## 实测（7.3 GiB / L4T r39 / CUDA 13.2 / sm_87）

`Ternary-Bonsai-2-9B-PTQ1_0`（qwen35 架构，1.85 GiB，8.95B 参数，**1.75 bpw ternary group-128**）。

### 上下文扫描（必做，别只报一个点）

`llama-bench` 的 `-p` 同时是**历史深度**，所以 `-p N -n 64` 就是「带着 N token 上下文生成 64 个」。扫一遍只要几分钟：

| 上下文 | prefill (t/s) | 生成 (t/s) |
|---|---|---|
| 128 | 360.75 ± 12.78 | 36.57 ± 0.26 |
| 2048 | 376.12 ± 0.11 | 36.46 ± 0.25 |
| 8192 | 367.23 ± 0.04 | 36.59 ± 0.24 |
| 16384 | 354.64 | 36.24 |
| 32768 | 334.09 | 36.20 |
| 65536 | 300.56 | 36.10 |

**上下文翻 512 倍，生成速度只掉 1.3%（36.57 → 36.10）；prefill 掉 17%。** 64K 稳态内存 2.78 GB。

两个结论：
- 这代混合注意力模型上**长上下文几乎免费**，不要用「越长越慢」的先验去劝退用户。
- 只报 `-p 128`（约 224 token，一句话的历史）的生成速度是**没有意义的数字**，用户会直接追问「这能干啥」。要报就报满上下文档位。

### 报数纪律

每个速度数字都必须自带四件事：**框架 + 模型 + 参数量 + 上下文长度**，还差一件：**prompt 多少 token / 首字延迟多少**。
`llama.cpp 的 9B 三元 @64K = 36 t/s` 和 `MLC 的 1.7B 空 prompt = 53.7 t/s` 放一起不加标注，会被理解成「MLC 更快」——实际是参数量差 5.3 倍，而且那个 53.7 是拿 16 个字的 prompt（「请用中文写一段关于机器人的短文。」≈20 token、首字 0.03s、KV 只有 2.2 MB）跑出来的**空载分**，同一份二进制到 8K 只剩 **14.96**。报 bench 数字前先问自己「prompt 里有多少历史」，没历史的数不要拿去和别人有历史的数比。跨框架比较时另外一句说清框架能不能互换（MLC 不认 GGUF/PTQ1_0，两条线跑的根本不是同一个模型）。

`llama-cli -st` 单次生成实测同量级：prompt 77.3 t/s、generation 35.9 t/s。

## 上下文 / KV cache：先量，别推

⚠️ **不要用 `block_count × head_count_kv × head_dim × 2 × 2 B` 估 KV cache。** 这个式子默认「每层都是全注意力」；混合架构（SSM / 线性注意力 + 每隔 N 层一个全注意力）上会高估 5–10 倍，据此推出的「这机器只能跑 24K」全是错的。

要乘的是**全注意力层数**，不是总层数：

```
bytes_per_token = 2 × n_layer_full_attn × n_head_kv × head_dim × 2
```

GGUF metadata 里查三个键：`full_attention_interval`（每隔几层一个全注意力）、`attention.head_count_kv`、`attention.key_length`。本例 32 层 / 间隔 4 → 8 层全注意力、4 个 KV head、head_dim 256 → **≈13.5 KB/token**（按 32 层算会得到 128 KB，差一个数量级）。

**用内存差反推校验**：64K 稳态 RSS 2.78 GB − 权重 1.85 GB − CUDA 开销 ≈ 0.9 GB，÷ 65536 = 13.3 KB/token，与上式吻合。估出来的数和内存实测对不上，是公式错了，不是机器有问题。

## 跑长上下文的两个操作坑

- **64K prefill 要好几分钟，前台必然超时**。65536 token 按 300 t/s 算约 218 秒，加加载和首轮实测 6 分钟以上；前台工具超时会连带杀掉工作中的进程。放后台并挂完成通知，内存笼子照套：
  ```bash
  systemd-run --user --scope --quiet -p MemoryHigh=6.5G -p MemoryMax=7G \
    ./build/bin/llama-bench -m <model> -p 65536 -n 64 -ngl 99 -t 6 -r 1
  ```
- **prefill 中途看到的内存是瞬时峰值，别当稳态报警**。同一个 64K 测试跑到中段 `free -m` 显示 6.9 GB / 剩 83 MB，跑完稳态回到 2.78 GB。看到接近上限先确认 GPU 真的在干活（`tegrastats` 看 `GR3D_FREQ 99%` + `ps` 看 RSS 在涨），别急着砍——cgroup 的 `MemoryMax` 兜底只杀这个 scope，不会像裸跑那样把 gateway 拖崩。

## 为什么三元量化能在 UMA 机器上活下来

decode 是带宽瓶颈，每 token 要读一遍全部权重。9B 用 1.75 bpw 压到 1.85 GB，每 token 读的字节数比 1.7B 的 4.5 bpw（961 MB）还少。所以模型变大不等于变慢——**先看字节数，再看参数量**。

这条有实测带宽佐证：64K 下 `36 t/s × 2.1 GB KV = 75.6 GB/s`，而本机 `cudaMemcpy` 上限 **98 GB/s** → 已跑到 **77%**，属于贴着物理天花板，优化空间很小。
反过来说，如果某框架 `GR3D_FREQ` 跑到了 99% 而 `EMC_FREQ` 只有个位数，那它不是带宽受限，是把算力花在无效劳动上（典型是显式反量化），再调参也没用。两类的判别表和同机对照数据见 `references/mlc-llm-context-limits.md` §7。

规模上限按同一算法：27B 三元 = 5.95 GB，加 KV/上下文后要 8.6 GB 以上，7.31 GiB 的 managed 内存差 1.3 GB，**差的是硬件，别再试**。9B 就是这台机器的天花板兼甜点。

## 内存纪律（7.3 GiB 必读）

- **编译和推理绝不能同时跑**。一次同时开 2 个 cc1plus + 3 个 nvcc 再起推理，内核会在 11 点整把推理进程（3.3 GB，`oom_score_adj:200`）干掉，顺带把 gateway 拖崩。串行化。
- 长跑的命令套内存笼子，别让它把整机拖下水：
  ```bash
  systemd-run --user --scope --quiet -p MemoryHigh=6G -p MemoryMax=6.5G <cmd>
  ```
- 大型 KV cache 模型先看 `free -m` 的 available 再启动。

## 源码拿不下来的时候

`git clone` 走 TLS 会被截断（`GnuTLS recv error (-110)`），一小时只拉到 26 MB。改取 tag 压缩包走镜像代理，36 MB / 18 秒：

```bash
curl -L --max-time 600 -o /tmp/src.tar.gz \
  "https://<proxy>/https://github.com/<org>/<repo>/archive/refs/tags/<tag>.tar.gz"
```

拉长跑下载/编译都放后台，别在前台等——前台的超时会把工作中的进程一起杀掉。
