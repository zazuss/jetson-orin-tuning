# Ollama Vision Inference on Memory-Constrained Jetson Orin

## Problem
On Orin Nano Super (8GB shared), background services (cosyvoice ~784MB, Hermes + OpenClaw gateways ~777MB) consume ~2.5GB before any model loads. Loading Qwen3.5-2B-Vision on top fails with `cudaMalloc: OOM`.

## Memory Cleanup Before Vision

```bash
# 1. Kill heaviest hog — cosyvoice TTS (~784MB)
kill $(pgrep -f cosyvoice-server)

# 2. Kill stale llama-server from previous failed Ollama loads
kill -9 $(pgrep -f llama-server) 2>/dev/null

# 3. Kill Chrome zombie processes (~70MB each)
pkill -f "chrome.*agent-browser-chrome"

# 4. Verify
free -m        # Should show 1.5-2.8GB free (was ~530MB)
curl -s localhost:11434/api/ps  # Should show empty models
```

## Direct Ollama API Call (working pattern)

Write request to temp file (avoid bash arg length limit):

```python
import base64, json, tempfile, subprocess, os

with open('img.jpg', 'rb') as f:
    b64 = base64.b64encode(f.read()).decode()

req = {'model': 'qwen3.5:2b-vision', 'prompt': 'Describe this image',
       'stream': False, 'images': [b64], 'keep_alive': 0}

with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
    json.dump(req, f); tmp = f.name

r = subprocess.run(['curl', '-s', '--max-time', '120',
     '-d', f'@{tmp}', 'http://localhost:11434/api/generate'],
     capture_output=True, text=True, timeout=180)
os.unlink(tmp)

# Parse streaming JSONL lines
for line in r.stdout.strip().split('\n'):
    try:
        d = json.loads(line)
        if d.get('response'): print(d['response'], end='')
        if d.get('done'): break
    except: pass
```

**Key parameter:** `keep_alive: 0` — auto-unloads model after inference, freeing GPU carveout for other processes.

## Failure Modes

| Symptom | Root Cause | Fix |
|---------|-----------|-----|
| curl returns HTML, not JSON | Stale llama-server holds carveout | `kill -9` the PID, retry |
| `Argument list too long` | base64 inline in bash | Write JSON to file, use `-d @file` |
| Parser gets no response | Ollama streaming JSONL | Parse line-by-line for `done: True` |
| Model loads but OOM on compute | NvMap carveout full | `sudo modprobe -r nvgpu && sudo modprobe nvgpu` then retry |
