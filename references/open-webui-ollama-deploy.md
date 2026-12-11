# Open WebUI + Ollama 部署（Jetson Orin，2026-08-21 实测）

Week 3 训练营任务「部署本地大模型 + Open WebUI 访问」。部署全链路踩坑记录，含最终可用状态。

## 最终可用状态

| 组件 | 状态 | 端口 |
|---|---|---|
| Open WebUI 容器 | docker run 常驻（restart always） | 3000 |
| Ollama（systemd） | `OLLAMA_NUM_GPU=0` CPU 模式 | 11434 |
| llama-server | 停（避免抢 GPU/CMA） | — |

账号：`orin@jetson.local` / `orin2026`（首次打开页面注册，注册后模型列表才出现）。
访问：浏览器开 `http://<Jetson-IP>:3000`，登录后选 `qwen3.5:2b-q4_K_M` 聊天。

## 启动命令（已知可用）

```bash
# 1. Ollama 走 systemd（CPU 模式固化）
echo 'Environment="OLLAMA_NUM_GPU=0"' | sudo tee /etc/systemd/system/ollama.service.d/cpu.conf >/dev/null
echo 'Environment="OLLAMA_HOST=0.0.0.0"' | sudo tee -a /etc/systemd/system/ollama.service.d/override.conf >/dev/null
sudo systemctl daemon-reload && sudo systemctl restart ollama

# 2. 防火墙放行容器→宿主 11434（UFW INPUT 默认 DROP 会拦！）
sudo ufw allow from 172.17.0.0/16 to any port 11434 proto tcp

# 3. Open WebUI 容器
docker rm -f open-webui 2>/dev/null
docker run -d --name open-webui --restart always -p 3000:8080 \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  -e WEBUI_NAME="Jetson Local LLM" \
  -v open-webui-data:/app/backend/data \
  --add-host=host.docker.internal:host-gateway \
  ghcr.io/open-webui/open-webui:main
# 拉镜像走代理（ghcr.io 国内直连慢）: export https_proxy=http://127.0.0.1:7890 http_proxy=http://127.0.0.1:7890
```

## 踩坑链（按发现顺序）

1. **启动极慢（每次 1.5-2 分钟）是正常的**：首次启动跑 alembic 数据库迁移（几十个 upgrade 步骤）+ 每次加载 sentence-transformers embedding 模型（all-MiniLM-L6-v2，~800MB 内存）。启动期间 `WebUI HTTP 502` / 日志停在 `Waiting for application startup` 别急，等 `HTTP 200` 为止。容器 health 可能显示 `starting`/`unhealthy` 但实际已可访问。

2. **容器→宿主访问被 UFW 拦**：`docker exec open-webui curl host.docker.internal:18082` 超时，但宿主自访问正常。`iptables -L INPUT` 看到 `policy DROP` + ufw 链 → 必须 `sudo ufw allow from 172.17.0.0/16 to any port <端口> proto tcp`。llama.cpp 18082 和 Ollama 11434 都要放行（取决于走哪条链路）。

3. **Ollama 默认只监听 127.0.0.1**：容器访问不到。`ss -tlnp | grep 11434` 看是 `127.0.0.1` 还是 `*`。改 `override.conf` 加 `OLLAMA_HOST=0.0.0.0`（记得 daemon-reload + restart）。

4. **WEBUI_AUTH=false 不豁免 API 认证**：`/api/models` 和 `/api/chat/completions` 仍返回 401。`WEBUI_AUTH=false` 只是跳过注册/登录 UI，API 层要 Bearer token。要免登录访问 API 需 `WEBUI_API_KEY=<key>` 环境变量（本次未完全验证）；**最可靠路径：不要设 WEBUI_AUTH，首次打开页面注册第一个账号**，注册后模型列表自动从 Ollama 拉取。

5. **模型列表空 = 没触发拉取**：Open WebUI 只在用户会话建立时从 Ollama 拉模型列表。`docker exec open-webui python3 -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:11434/api/tags', timeout=5).read())"` 能拿到列表但 `/api/models` 空 → 先注册/登录用户。WebUI 内部 model 表（SQLite webui.db）有 `model` 表，拉取后才有行。

6. **Ollama 加载模型 OOM 的根因是 CMA 耗尽，不是内存不够**：`CmaFree: 9428 kB`（`cat /proc/meminfo | grep Cma`）时 Ollama 任何 GPU 加载都报 `NvMapMemAllocInternalTagged: error 12` + `cudaMalloc failed: out of memory`。Open WebUI 自身（uvicorn，加载 embedding ~800MB）+ 其他 GPU 进程把 CMA 吃光。**两个缓解**：
   - 重启/`sudo modprobe -r nvgpu && sudo modprobe nvgpu` 清 CMA（终极手段，但要重启所有 GPU 服务）
   - **`OLLAMA_NUM_GPU=0` CPU 模式**：Ollama 不再 cudaMalloc，直接绕过 CMA 问题。Qwen 2B Q4 在 CPU 上也能聊（打卡够用，速度明显慢于 GPU 但可用）。本次最终方案。
   - 注意：systemd 里设环境变量要 `Environment="..."` 格式写进 drop-in conf，直接 `echo 'OLLAMA_NUM_GPU=0'` 不带引号/等号格式不生效。

7. **Ollama 的 qwen3.5:2b 默认 num_ctx 巨大**（modelfile 里 65536）→ GPU 模式必 OOM。API 调用可传 `"options":{"num_ctx":2048}` 显式缩小。

8. **Ollama 日志定位**：`journalctl -u ollama --since "5 min ago" --no-pager`。OOM 典型尾部：`ggml_backend_cuda_buffer_type_alloc_buffer: allocating XXX MiB ... cudaMalloc failed` + `llama-server terminated ... segmentation fault`。

9. **pkill 自误杀**：`pkill -f "ollama"` 会匹配到当前 shell 的命令行（含 "ollama" 字样）把自己杀掉（exit -15）。用 `pkill -x ollama` 或字符类 `pkill -f "olla[m]"`。

10. **curl 测试用 python -c 一步到位**：容器内没 curl，用 `docker exec open-webui python3 -c "import urllib.request; ..."`。

## 测试命令速查

```bash
# Ollama 直接推理（绕过 WebUI 验证模型/内存）
curl -s http://127.0.0.1:11434/api/chat -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5:2b-q4_K_M","messages":[{"role":"user","content":"你好"}],"stream":false,"options":{"num_ctx":2048}}'

# WebUI 就绪探针
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:3000

# WebUI 模型列表（注册后）
TOKEN=$(curl -s -X POST http://127.0.0.1:3000/api/v1/auths/signin -H "Content-Type: application/json" \
  -d '{"email":"orin@jetson.local","password":"orin2026"}' | python3 -c "import sys,json; print(json.load(sys.stdin).get('token',''))")
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:3000/api/models

# CMA 健康检查（<80MB 前先清）
cat /proc/meminfo | grep Cma
```

## 与已有环境的冲突

- **llama-server（18082 hermes-qwen-vision）与 Ollama 不能共存**：两个 GPU 推理服务抢 NvMap/CMA。Open WebUI 走 Ollama 时停 llama-server（`sudo systemctl stop hermes-qwen-vision`），Hermes 视觉模型需要时再启。
- 已有 ollama.service drop-ins（gpu.conf 等）带 `GGML_CUDA_*` GPU 优化参数——CPU 模式下这些参数无害但可保留。
