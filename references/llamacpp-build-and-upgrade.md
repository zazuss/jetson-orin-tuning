# llama.cpp 本地构建与「要不要升级」的判断

## 先查清楚本机是什么

两条可能的安装路径，都要看，别只查 PATH（多半不在 PATH 里）：

```bash
# 1) Hermes 工具集预编译包（CUDA arm64）
~/.hermes/tools/llamacpp-cuda-*-linux-arm64/llama-cli --version
# 2) 手动源码构建
~/<任意构建目录>/build/bin/llama-cli --version
```

输出形如 `version: 0.5.0-dev (build 11370)` —— 即 semver + build 号两套编号同时存在。

## 编号陷阱

- 上游已改用 **semver** 发布（`v0.8.0` 这类），同时 nightly 还带 `bNNNNN` 构建号。
- **别拿 dev build 号跟 semver tag 直接比大小**，会得出错误的“落后十几个版本”。
  正确做法：拿本机 semver 和 GitHub `releases/latest` 的 `tag_name` 对齐。

```bash
curl -s https://api.github.com/repos/ggml-org/llama.cpp/releases/latest \
  | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['tag_name'],d['published_at'])"
```

需要看具体改了什么就读 release body 的 bullet（`releases?per_page=8` 一次拿到多个版本）。

## 0.x → 1.x 的大版本会破坏命令行和本机 patch

semver 从 0.x 跳到 1.0.0 时（ggml 一同跳 1.0.0），release body 里的 “API changes” 就是升级成本清单：

- 删掉几十个 deprecated 函数、`llama_set_warmup`、`defrag_thold` —— 任何改过量化/ggml 源码的本地 patch
  （三值、自定义量化）会在编译期直接报错；这种版本没有干净的 upstream 可 rebase，只能硬合。
- 命令行语义会变，**升级后先跑 `--help` 再改脚本**，别照旧脚本抄：

```bash
./build/bin/llama-cli --help | grep -iE 'flash-attn|single-turn'
# -fa 必须带值：-fa on|off|auto（裸写会把下一个参数当值，报 unknown value for --flash-attn: '-ngl'）
# -no-cnv 已删除，单轮改成 -st / --single-turn
```

- `llama-cli` 默认不再打印加载日志，模型 buffer / KV buffer / graph 全静默；
  要加 `-v` 才看得到 `llama_kv_cache: size = ...` 这类分配明细。测内存的人少了这一步会以为构建坏了。

## 该升的理由（只有这三类）

1. **要跑新的模型家族**——当前构建不识别它的架构就是硬阻塞。
2. **要新能力**——比如端到端音频（LFM3-Audio-2B / LFM3-Omni 这类单模型做 ASR+TTS+流式对话），
   以及随之而来的 mtmd 音频流接口、新增 TTS 后端。
3. **本机实测到的性能缺陷**——有数字（tokens/s、prefill 耗时）对比才升，别凭“新版应该更快”。

## 不该升的理由

- release notes 里大半是**其他后端**的 kernel 优化（OpenCL / Hexagon / SYCL / Vulkan）——
  Orin 走 CUDA，这些跟本机无关。
- 新增 sampler 参数、命令行选项——不用就是纯风险。

**升级的真实成本不在下载，在重测**：`llama-server` 的参数名/默认值会变，
Hermes 若把模型指向本地 llama-server，升完必须把整条链路（启动参数 → 首 token → 中止）重跑一遍。

## 真要升时怎么做（两步，别手拧）

```bash
hermes pm lock --bump llamacpp-cuda   # 只改这一个工具的版本钉，别用全局 pm update（会动其它包）
hermes pm install                    # 重拉包；会连带 cudart-llama-b<版本> 一起下
```

**升完必验两件事，只查版本号等于没验：**
1. `llama-cli --version` 能正常打出 semver + build 号
2. **实际跑一次短推理**（几个 token 就够）—— CUDA arm64 在 Orin 上最容易踩的是
   `libgomp` / `cudart` 不匹配，这类问题只会在加载模型或第一帧计算时暴露，版本号照样是对的

若 Hermes 把模型指向本地 `llama-server`，还要把整条链路（启动参数 → 首 token → 中止）再跑一遍（见上）。

## 从源码编 1.x（7 GB 板子上的实际数字）

```bash
export https_proxy=http://127.0.0.1:7890   # GitHub 直连不通时
git clone --depth 1 --branch v1.0.0 https://github.com/ggml-org/llama.cpp.git ~/llama-cpp-v1
cd ~/llama-cpp-v1
PATH=/usr/local/cuda/bin:$PATH cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_CUDA_COMPRESSION_MODE=size \
  -DGGML_CUDA_FA=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
PATH=/usr/local/cuda/bin:$PATH cmake --build build -j3 --target llama-cli llama-bench llama-server
```

- **`-j3` 不是 `-j6`**：板上常驻已占约 3 GB，可用仅 4 GB 上下，ggml-cuda 单个 `.cu` 的模板实例化能吃到 2–3 GB，开满核会被 OOM kill 掉、白跑一轮。
- 实测 `-j3` 全程约 40 分钟（CUDA 13.2 / arch 87，重的全在 ggml-cuda）。
- configure 输出里必须确认这一行，它决定 KV 类型能不能跑：

```
FlashAttention K-V type combinations: f16-f16;q4_0-q4_0;q8_0-q8_0;bf16-bf16;f8_e4m3-f8_e4m3
```

`f8_e4m3` 只在 K/V 同时设时在列，混搭（K=f16,V=f8）没编进去。

### 后台编译别把 `nohup … &` 套进后台 wrapper

`nohup cmd &` 再被后台工具包一层时，外层脚本会立刻以 exit 0 结束 —— 收到“进程完成”通知时编译其实还在跑，报进度就会报错。用标记行轮询判定：

```bash
nohup bash -c 'PATH=/usr/local/cuda/bin:$PATH cmake --build build -j3 --target llama-cli llama-bench llama-server \
  > ~/.hermes/logs/build.log 2>&1; echo "EXIT=$?" >> ~/.hermes/logs/build.log' &
# 另起监视循环，等标记出现才算完成
while ! grep -q '^EXIT=' ~/.hermes/logs/build.log; do sleep 15; done
```

看到 `EXIT=` 之前，任何“完成”通知都只代表启动器退出了。

## 时间口径

没被新模型/音频能力卡住时，默认答案就是**不升**，把升级排到“真正需要那个能力”的那个项目开头，
和那条线的其它工作一起测一次，而不是为升级单开一轮。

## 旧的源码构建目录

没有 git 元信息、版本停在很早（如 0.2.0-dev）、体积 1 GB 级的旧 `build/` 目录，
通常与 pm 装的 CUDA 包完全重复。清理前**先列出清单和体积再问**，别直接删。
