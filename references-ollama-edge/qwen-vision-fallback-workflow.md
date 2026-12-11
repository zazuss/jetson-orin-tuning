# Qwen Vision Fallback Workflow (Ollama)

When the active conversation model lacks native vision (e.g. deepseek-v4-flash),
use Qwen3.5:2b-vision via Ollama as a local fallback for image analysis.

## Trigger

User sends an image in a session where the active model can't see it.
User signal: "你唤起qwen啊" — they expect you to proactively use Qwen.

## Prerequisites

```bash
# Check if Ollama is running and has the vision model
curl -s http://localhost:11434/api/ps | python3 -m json.tool
```

Expected: `qwen3.5:2b-vision` (or `qwen3.5:2b-vision-64k`) in models list.

## Memory Cleanup (Jetson Orin)

The vision model needs ~1.2GB free GPU memory. Clean before loading:

- Kill cosyvoice TTS server (~784MB) if not needed
- Kill stale Chrome zombie processes (~350MB total) from Hermes browser tool
- Target: >1.5GB free (`free -m`)

## API Call Pattern

Non-streaming with concise prompt (avoid context length issues):

```bash
curl -s --connect-timeout 10 --max-time 180 \
  http://localhost:11434/api/generate \
  -d '{"model":"qwen3.5:2b-vision",\
       "prompt":"用中文一句话描述这张图片内容",\
       "stream":false,\
       "images":["<base64_data>"]}'
```

## Pitfalls

1. **First call is slow** (~1-2min) — Ollama loads model into GPU memory. Subsequent calls fast (~28 tok/s).
2. **Context length limit** (4096 default) — open-ended prompts hit limit. Use specific concise prompts.
3. **Streaming output** — parse line-by-line, each line is a separate JSON object.
4. **Stale llama-server** — if a previous attempt left a stale process with old params, `pkill -f llama-server` before retrying.
