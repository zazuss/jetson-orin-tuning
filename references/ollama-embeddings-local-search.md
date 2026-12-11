# 本地 embedding + 语义检索（Jetson + ollama + bge-m3）

用途：给 `~/.hermes/notebook/`、`~/.hermes/memories/`、`~/.hermes/skills/` 做**语义**检索——FTS5 全文搜不到的模糊回忆（原话里没有关键词、但意思相近）。也在任何本地向量化需求（RAG、去重、聚类）下复用。

## 一、起 embedding 服务

```bash
# 1) 拉模型
ollama pull bge-m3          # 1.2GB, 1024 维, 中文最强的小 embedding 模型
ollama list | grep bge
```

**坑：ollama 的 CDN 在国内会 DNS 超时**（`lookup <hash>.r2.cloudflarestorage.com ... i/o timeout`），症状是 pull 卡在看起来已经完成的最后一块、反复 `part N stalled; retrying`。模型仓库本身（registry.ollama.ai）能通，卡的是 Cloudflare R2 的 blobs。

```bash
# 修：让 daemon 走代理（代理必须挂在 ollama serve 进程的环境里，不是 pull 命令上）
/usr/bin/verge-mihomo -d ~/mihomo_run    # 后台起代理，等 7890 监听
curl -x http://127.0.0.1:7890 -sS -o /dev/null -w "%{http_code}\n" --max-time 15 https://www.google.com
# 停掉旧 daemon，带代理重启，再续传
pkill -x ollama        # 用 -x 精确匹配；pkill -f "ollama serve" 会连自己的 shell 一起杀
HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 ollama serve
ollama pull bge-m3     # 续传
```

注意 `pkill -f "ollama serve"` 会匹配到执行该命令的 shell 自身（命令行里含这个字符串）导致自杀式终止，用 `pkill -x ollama`。

## 二、确认真的走了 GPU

```bash
ollama ps
# NAME          SIZE     PROCESSOR    CONTEXT
# bge-m3:latest 664 MB   100% GPU     4096     <- 判据
```

启动日志里的这行是**支持性证据**（说明 ollama 认得这块 iGPU，带 JetPack 专用 CUDA 库）：
```
inference compute id=0 library=CUDA compute=8.7 description=Orin libdirs=ollama,cuda_jetpack6 type=iGPU
```

**坑：`cudaMalloc failed: out of memory`（embedding 模型加载时）不是「Jetson 不支持 GPU」**。在 8GB 统一内存上，并发任务（cargo 编译、1.2GB 模型下载、另一个推理服务）会把内存吃掉，模型加载的 605MB 分配就失败。腾出内存后重试即成功。定位顺序：先 `free -h` / `ps aux --sort=-%mem`，再看 ollama 日志有没有 CUDA 初始化行，最后才怀疑硬件。

实测性能（Orin Nano Super, MAXN_SUPER, bge-m3）：

| 设备 | 吞吐 | 5128 片段索引耗时 |
|---|---|---|
| **GPU** | ~14 片段/s | **6 分 20 秒** |
| CPU | ~1.4 片段/s | ~60 分钟 |

常驻占用 664MB（GPU 统一内存），`OLLAMA_KEEP_ALIVE` 到期自动卸载——要常驻就交给 systemd，别放在临时 shell 里。

`/api/embed`（批量，新接口）比 `/api/embeddings`（单条）快得多，索引时按 batch 调用（8-16 条一批）。

## 三、vsearch：检索工具本体（Rust）

**为什么用 Rust**：这个用户不看代码，所以选**运行时最不容易坏**的形态——编译成单一二进制后不依赖 Python 版本 / venv / 包升级，扔在 `~/.local/bin` 就永久可用。这是「给不看代码的用户做工具」的通用判据，不是 Rust 崇拜。

设计取向：**依赖最小 + 同步 IO**，主动避开最容易出错的 async/生命周期：
- `ureq`（同步 HTTP，带 `json` feature）+ `serde` + `serde_json`，仅此三个
- 不引 tokio、不引 dirs/sqlite
- 服务器地址写死 `http://127.0.0.1:11434`，模型写死 `bge-m3`

```bash
vsearch index            # 重建索引：扫 notebook/ + memories/ + skills/ → 切块 → 向量 → ~/.hermes/vsearch/index.json
vsearch query "模糊的问题" [k]   # 语义检索 top-k，输出 相关度 + 来源文件 + 行号 + 原文
vsearch stats            # 索引构成（按文件统计片段数）
```

### 切块规则（决定检索质量）

按以下边界切，块上限 ~900 字符：
1. **空行**
2. **`#` 开头的标题行**
3. **单独成行的 `§`** ← 这是 `~/.hermes/memories/*.md` 的条目分隔符

第 3 条是必须的：只按空行/标题切的话，一份 memories 文件会被切成几个巨大的块（条目之间是 `§` 不是空行），命中一个块只给一个相似度，粒度全废；加上 `§` 切分后 MEMORY/USER 从「一大块」变成 26+18 个可命中的独立条目。切块时 `§` 行本身不进入块。

### 索引来源与淹没效应

`notebook/` + `memories/` 只有 ~70 个片段，`skills/` 有 5000+ 个——总量 5128 片段里 skills 占 98%。技能文档检索有用，但会让「记事本里的私人结论」在 top-k 里被挤掉。要在意的话按来源过滤或对 notebook/memories 加权。全量重建 6 分钟（GPU），目前没做增量。

## 四、Rust 构建坑（本机）

```bash
# 装工具链（不装系统源里的老 rustc）：中科大镜像
curl -sSfL "https://mirrors.ustc.edu.cn/rust-static/rustup/dist/aarch64-unknown-linux-gnu/rustup-init" -o /tmp/rustup-init
RUSTUP_DIST_SERVER=https://mirrors.ustc.edu.cn/rust-static /tmp/rustup-init -y --profile minimal --default-toolchain stable
# 配 crates 稀疏索引镜像，否则依赖拉不动
# ~/.cargo/config.toml: [source.crates-io] replace-with='ustc' / [source.ustc] registry="sparse+https://mirrors.ustc.edu.cn/crates.io-index/"
```

- **cargo 会继承死代理**：环境里有 `HTTPS_PROXY=127.0.0.1:7890` 而 mihomo 没跑时，报 `Failed to connect to mirrors.ustc.edu.cn:443 over proxy 127.0.0.1`。构建前 `unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy` + `export CARGO_HTTP_PROXY=""`。
- **`ureq` 2.x 的 `post()` 收 `&str` 不收 `String`**：`ureq::post(format!(...))` 报 `E0308 expected &str, found String`。先 `let url = format!(...);` 再 `ureq::post(&url)`。
- **别把引用塞进排序结构**：打分排序用 `Vec<(f32, usize)>`（存下标）而不是 `Vec<(f32, &Chunk)>`，最后 `&chunks[i]` 取值。借用检查器在「先借 chunk 再排序再打印」这种链上最容易卡住，存下标一次通过。
- **编译本身吃内存**：cargo 首次编译（拉依赖 + 编译几十个 crate）与 embedding 模型加载并发时，会把 ollama 的 cudaMalloc 挤失败——两个重活别同时干。
