# Open WebUI on Jetson (deployed 2026-08-21, Orin Nano Super, JetPack 6.2)

Dockerized Open WebUI front-end for local Ollama/llama.cpp models on Jetson.
Browser access from phone/PC, used for Seeed Week 3 训练营 打卡 (本地大模型 + Open WebUI).

## Deploy command (working)

```bash
docker rm -f open-webui
docker run -d --name open-webui --restart always -p 3000:8080 \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  -e WEBUI_NAME="Jetson Local LLM" \
  -v open-webui-data:/app/backend/data \
  --add-host=host.docker.internal:host-gateway \
  ghcr.io/open-webui/open-webui:main
```

- Image ~3GB; in China pull via proxy or daocloud mirror.
- Data persists in volume `open-webui-data` (re-created containers keep accounts/models).
- Port 3000 on host.

## Critical pitfalls (all hit this session)

1. **First boot takes 2-3 min** — loads SentenceTransformer embedding model, logs show
   `Waiting for application startup` then `seed_defaults`. HTTP 502 during boot is NORMAL.
   Health check flips `starting` → `unhealthy` then `healthy`. Wait for HTTP 200.
   Every container restart re-loads embedding (~2 min) — be patient, don't kill it.

2. **`WEBUI_AUTH=false` does NOT disable API auth.** Page loads (200) but
   `/api/models` and `/api/chat/completions` return 401/Not authenticated.
   The browser UI is unusable anyway because model list is empty without a user session.
   → Use normal auth: let first visitor register (signup page), then models appear.

3. **Model list empty until a user registers.** Open WebUI pulls Ollama models
   per-user-session. Register via UI or:
   ```bash
   curl -X POST http://127.0.0.1:3000/api/v1/auths/signup -H "Content-Type: application/json" \
     -d '{"name":"orin","email":"orin@jetson.local","password":"orin2026"}'
   ```
   Email MUST look valid (has a dot in domain) — `orin@local` is rejected.
   After signup, `GET /api/models` (with Bearer token) lists Ollama models.

4. **Ollama listens on 127.0.0.1 by default** → container can't reach it.
   Fix: `Environment="OLLAMA_HOST=0.0.0.0"` in `/etc/systemd/system/ollama.service.d/override.conf`,
   then `systemctl daemon-reload && systemctl restart ollama`. Verify `ss -tlnp | grep 11434` shows `*:11434`.

5. **UFW firewall blocks docker0 → host.** Default INPUT policy is DROP; container
   traffic to host ports times out even with `host.docker.internal` mapped.
   ```bash
   sudo ufw allow from 172.17.0.0/16 to any port 11434 proto tcp
   sudo ufw allow from 172.17.0.0/16 to any port 18082 proto tcp   # if llama-server backend
   sudo ufw allow 3000/tcp                                          # for phone/PC access
   ```

6. **Ollama GPU mode OOMs when CMA is fragmented.** Symptom: direct `curl /api/chat`
   works once, then `cudaMalloc failed: out of memory` with `NvMapMemAllocInternalTagged: error 12`
   even though `free -h` shows plenty. Check: `grep Cma /proc/meminfo` → `CmaFree` near zero.
   Contributors: Open WebUI's own uvicorn (~800MB) + embedding model eat CMA; nvgpu holds
   fragments after model load/unload.
   Fixes (in order of preference):
   - **Stop competing inference services first, keep GPU mode.** Ollama default GPU mode is
     6-10x faster (29.8 tok/s vs 3-5 CPU). The OOM is almost always another service holding
     CMA (vision llama-server, Open WebUI) — stop it, restart ollama, GPU mode works again.
     Verified 2026-08-21: after killing vision llama-server, Ollama loaded on CUDA0
     (KV/compute buffers all GPU) at 29.8 tok/s with NO config change.
   - Free CMA: kill llama-server, `sync && echo 3 > /proc/sys/vm/drop_caches && echo 1 > /proc/sys/vm/compact_memory`, restart ollama (recover ~6-10MB — often not enough)
   - **Reboot** — full CMA recovery (most reliable)
   - **CPU mode fallback** (`OLLAMA_NUM_GPU=0` systemd drop-in) — ⚠️ **unreliable**:
     the env var may NOT actually load (verified: `cat /proc/<pid>/environ | grep OLLAMA_NUM_GPU`
     returned nothing after `systemctl restart`), yet the model still ran — because GPU
     became available once the competing service stopped. Treat this as a side effect of
     freeing memory, NOT a working config knob. If the env truly doesn't load, GPU mode is
     what's actually running (and that's fine/desired). Don't ship cpu.conf as a permanent
     fix — delete it once memory contention is resolved.

7. **llama-server (18082) and Ollama both running = memory fight.** They share GPU/CMA.
   Run ONE at a time. For Open WebUI use Ollama (native model discovery).
   If user needs llama-server (Qwen vision with `--reasoning off`), stop Ollama first.

8. **Chat API from CLI may return empty/400 even when UI works** — Open WebUI
   `/api/chat/completions` needs the Bearer token; without auth returns 401.
   For 打卡 purposes the browser UI is the deliverable; don't burn time on CLI chat tests.

## Verify

```bash
curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:3000          # expect 200
docker exec open-webui python3 -c \
  "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:11434/api/tags', timeout=5).read()[:120])"
# sign in → get token → GET /api/models → expect model ids
```

## Network topology note

Jetson lives in 宿舍 WiFi; user's PC/phone on 公司内网 (client isolation) — LAN IP
unreachable across networks. Tailscale is the fix: **installed 2026-08-21 on Jetson**
(`curl -fsSL https://tailscale.com/install.sh | sh` via proxy 7890 — direct download
times out), `tailscale up --ssh` prints a login URL; device appears in tailnet after
user authenticates from browser. Access WebUI cross-network at `http://<tailscale-ip>:3000`
(also enables SSH back into Jetson from anywhere). UFW must allow the tailscale interface
or the tailscale IP's port 3000 once in use.
