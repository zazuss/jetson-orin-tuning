# Remote Download of GGUF Files (SSH → Windows)

Techniques for downloading large GGUF files to a remote Windows machine via SSH, covering the pitfalls encountered on this setup.

## Context

- **Source**: HuggingFace mirror (hf-mirror.com) — requires `--no-check-certificate` / `verify=False`
- **Target**: Windows 11 via OpenSSH server
- **Network**: Behind Chinese firewall — hf-mirror accessible, Wikimedia blocked
- **SSH**: MSYS2/Git Bash on the remote side — `bash` wrapping cmdlets, terminal group errors are cosmetic

## Preferred Method: Python Script via SCP

**Why not inline Python (`ssh ... "python -c '...'"`)?**
- Single quotes inside the Python string clash with SSH quoting
- Double quotes get mangled by the shell layer
- Multi-line scripts become unreadable

**The reliable pattern:**

```bash
# 1. Write script locally
write_file dl_model.py # with the content below

# 2. SCP to Windows
scp /tmp/dl_model.py "user@host:D:\\models\\dl.py"

# 3. Run via SSH
ssh user@host "python D:\\models\\dl.py"
```

### Script Template

```python
import requests, os, time

url = 'https://hf-mirror.com/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf'
tmp_name = r'D:\models\Qwen3.5-9B-Q4_K_M.dl'   # temp file
final_name = r'D:\models\Qwen3.5-9B-Q4_K_M.gguf' # final file

# Download with streaming + progress
resp = requests.get(url, stream=True, verify=False, timeout=300)
resp.raise_for_status()
total = int(resp.headers.get('content-length', 0))
with open(tmp_name, 'wb') as f:
    downloaded = 0
    for chunk in resp.iter_content(chunk_size=8192):
        if chunk:
            f.write(chunk)
            downloaded += len(chunk)
            # Optional: periodic progress
            if downloaded % (20 * 1024 * 1024) < 8192:
                print(f'  {downloaded//1024//1024}MB / {total//1024//1024}MB')

# Rename to final (handles locked file gracefully)
for i in range(10):
    try:
        if os.path.exists(final_name):
            os.remove(final_name)
        os.rename(tmp_name, final_name)
        break
    except PermissionError:
        time.sleep(3)
else:
    # File still locked — schedule for deletion on reboot
    import ctypes
    ctypes.windll.kernel32.MoveFileExW(tmp_name, None, 4)  # DELETE_ON_REBOOT
    # Keep as .dl or rename to _v2.gguf as fallback
    os.rename(tmp_name, r'D:\models\Qwen3.5-9B-Q4_K_M_v2.gguf')
```

## Alternative: curl.exe via SSH

Works for simple cases but has pitfalls:

```bash
ssh user@host "curl.exe -k -L -C - -o D:\\models\\model.gguf https://..."
```

**Pitfalls:**
- `-k` (insecure) needed for hf-mirror (self-signed or mismatched cert)
- `-C -` enables resume — useful but can mask partial failures
- Write errors (exit 23) happen if the file is locked by another process (e.g. Windows Defender scanning the incomplete file)
- The `del` prefix before curl helps clear the old file but `del` itself can fail if locked

## Windows File Locking

The incomplete `.gguf` file can become locked by an unknown process (likely **Windows Defender real-time scanning**):

**Symptoms:**
- `PermissionError: [WinError 32]` on `os.remove()` / `del`
- curl exit code 23 "client returned ERROR on write"
- No process shows as holding the file via `tasklist`

**Workarounds (in order of preference):**
1. **Temp file + rename** (best): Download to `.dl`, then rename. The new file is never locked because it was created fresh.
2. **Schedule deletion on reboot**: `MoveFileExW(path, None, 4)` — the file is removed when Windows restarts.
3. **Rename to **`_v2`**: If the old file won't budge, just use a different name (`model_v2.gguf`). Same content.

## Python Version Compatibility

Older Python on Windows (< 3.9) does **not** support `context=` in `urllib.request.urlretrieve()`:

```python
# FAILS on Python < 3.9:
urllib.request.urlretrieve(url, path, context=ctx)

# Alternatives:
# 1. Use 'requests' library (preferred — already installed in conda environments)
# 2. Use urllib.request with build_opener:
import urllib.request, ssl
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE
opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
urllib.request.install_opener(opener)
urllib.request.urlretrieve(url, path)
```

## Verification

After download, verify the file is a valid GGUF:

```python
import os
f = r'D:\models\model.gguf'
s = os.path.getsize(f)
print(f'Size: {s} bytes ({s/1024/1024:.0f} MB)')
with open(f, 'rb') as fh:
    magic = fh.read(4)
print('GGUF magic check:', 'OK' if magic == b'GGUF' else 'FAIL')
```

Expected magic bytes: `47 47 55 46` (`GGUF` in ASCII).
