---
title: Vision Proxy Pipeline — Hermes → vision-proxy → Ollama on Jetson Orin
---

# Vision Proxy Pipeline: Hermes → vision-proxy.py → Ollama

## Architecture

On this Jetson Orin setup, vision image analysis flows through three layers:

```
用户微信图片 → Hermes Gateway → vision-proxy.py (:18080) → Ollama (/api/generate)
```

- **Hermes config**: `auxiliary.vision` section, provider=openai, points to `http://127.0.0.1:18080/v1`
- **vision-proxy.py**: Python HTTP server at `~/.hermes/scripts/vision-proxy.py`, translates OpenAI `image_url` format → Ollama `/api/generate` format
- **Ollama**: Serves the vision model (e.g. `qwen3.5:2b-vision-64k`) on port 11434

## Key Design Decisions

### Why a Proxy?

Hermes sends images in OpenAI `image_url` format (base64 data URLs). Ollama uses a different format — `images` field in the message body. The proxy translates between them, so Hermes doesn't need a custom Ollama vision adapter.

### Port Management

| Service | Port | Notes |
|---------|:----:|-------|
| Ollama | 11434 | Default, no conflict |
| vision-proxy.py | **18080** | NOT 8080 — CosyVoice TTS server occupies 8080 |
| CosyVoice TTS | 8080 | Started on boot |

**Critical**: If you see "address already in use" when starting vision-proxy, check if CosyVoice is on 8080. Start the proxy with explicit port arg:
```bash
python3 ~/.hermes/scripts/vision-proxy.py 18080
```

### Hardcoded Model Name

`vision-proxy.py` line 7 hardcodes `MODEL = "qwen3.5:2b-vision"`. If you create a new Ollama model variant (e.g., `qwen3.5:2b-vision-64k` with larger context), **you must update this line** or the proxy will keep using the old model.

The `num_ctx` parameter IS passed through correctly — the proxy reads `options["num_ctx"]` from the OpenAI-style request and forwards it to Ollama's `options` dict (line 67).

## Procedure: Increasing Vision Model Context Size

When the user reported context being too small (4K instead of 64K), the full fix involves **five steps**:

### 1. Create a New Ollama Model with Larger Context

```bash
cat > /tmp/Modelfile-vision-64k << 'EOF'
FROM /home/orin/.ollama/models/blobs/sha256-de29b9956dfa590d6ee94d834d418c2cb09826a2e2069cc9cc433749994764d1
FROM /home/orin/.ollama/models/blobs/sha256-7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7
TEMPLATE {{ .Prompt }}
PARAMETER top_p 0.95
PARAMETER num_ctx 65536
PARAMETER temperature 0.7
PARAMETER top_k 20
EOF

ollama create qwen3.5:2b-vision-64k -f /tmp/Modelfile-vision-64k
```

**Note**: Use `ollama show <model> --modelfile` to get the existing Modelfile content as a starting point.

### 2. Set KV Cache to q4_0

Add to Ollama's systemd drop-in (`/etc/systemd/system/ollama.service.d/gpu.conf`):
```
Environment="OLLAMA_KV_CACHE_TYPE=q4_0"
```

Then restart:
```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

Without q4_0 KV cache, the 64K context KV cache would be ~1.6GB (F16) instead of ~400MB (q4_0) — likely exceeding the 4GB carveout.

### 3. Update vision-proxy.py with New Model Name

```bash
# In ~/.hermes/scripts/vision-proxy.py, change line 7:
MODEL = "qwen3.5:2b-vision-64k"   # was "qwen3.5:2b-vision"
```

### 4. Update Hermes Config

```yaml
auxiliary:
  vision:
    provider: openai
    model: qwen3.5:2b-vision-64k    # was qwen3.5:2b-vision
    extra_body: {num_ctx: 65536}    # was 4096
```

In `~/.hermes/config.yaml`.

### 5. Restart vision-proxy

```bash
# Kill old
pkill -f vision-proxy
sleep 1
# Start new on correct port
cd ~/.hermes/scripts && nohup python3 vision-proxy.py 18080 &
# Or via terminal(background=true) in Hermes
```

### Step Order Matters

1. Create Ollama model first (model doesn't need restart — new models are available immediately)
2. Update Ollama env + restart (this briefly interrupts service)
3. Update vision-proxy.py (requires restart in step 5)
4. Update Hermes config (no restart needed — picked up on next vision request)
5. Restart vision-proxy (final step)

## Troubleshooting

### First Request After Model Change Always Times Out

The first inference request after creating/changing a vision model triggers model loading in Ollama. The model needs to be paged into GPU memory, which can take **1-2 minutes**. Subsequent requests are fast (~28 tok/s on 2B model).

```bash
# First request: curl -s --max-time 90 ...  (increase timeout significantly)
# Second request: curl -s --max-time 10 ...  (fast, model already loaded)
```

**Don't panic at the timeout** — just retry. The `ollama ps` output will show the model is loaded once it's ready.

### Open-Ended Prompts Generate Excess Tokens

Qwen3.5 vision models (with thinking mode) can generate extremely long responses to short prompts. A prompt like "你好，说一句简短的话" generated **2342 tokens** in one session. Always constrain output in tests:

```bash
# Use num_predict to limit output length
curl -s http://localhost:11434/api/generate \
  -d '{"model":"qwen3.5:2b-vision-64k","prompt":"你好","options":{"num_ctx":65536,"num_predict":20}}'
```

The `num_predict` parameter limits generated tokens. Without it, the model may fill the entire 64K context with answers to open-ended prompts.

### Vision Model Not Responding After Changes

Check each layer:

```bash
# 1. Is Ollama running the right model?
curl -s http://localhost:11434/api/generate \
  -d '{"model":"qwen3.5:2b-vision-64k","prompt":"hi","stream":false}' \
  | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(d.get('response','ERROR')[:100])"

# 2. Is vision-proxy running?
ss -tlnp | grep 18080

# 3. Does the proxy forward correctly?
curl -s http://127.0.0.1:18080/v1/chat/completions \
  -d '{"model":"qwen3.5:2b-vision-64k","messages":[{"role":"user","content":"hi"}]}' \
  | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(d.get('choices',[{}])[0].get('message',{}).get('content','ERROR')[:100])"

# 4. Hermes config check
grep -A 6 'vision:' ~/.hermes/config.yaml
```

### vision-proxy Won't Start

```bash
# Check port conflict
ss -tlnp | grep -E '(8080|18080)'

# If 8080 is in use, it's likely CosyVoice
# Use 18080 instead: python3 vision-proxy.py 18080
```
