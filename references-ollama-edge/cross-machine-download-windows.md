# Cross-Machine GGUF Download: Windows via SSH

Download large GGUF files (~5.5 GB) from hf-mirror.com / Hugging Face directly to a **remote Windows machine** via SSH, bypassing the Jetson as an intermediary.

## Problem

Direct approaches fail:
- `curl -k -L -C -` → write error (exit 23) on large files through xethub CDN redirects
- PowerShell `Invoke-WebRequest` → SSL/WebException (certificate chain issues on older Windows)
- Inline Python via SSH (`python -c "...")` → quoting hell with single/double quotes
- `del /f /q` → file locked by unknown process (Windows Defender scan?)
- SCP to existing file → PermissionError if file is in use

## Working Approach (Verified)

### 1. Write Python script locally

```python
# /tmp/dl_model.py
import urllib.request, ssl, os, time

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

url = 'https://hf-mirror.com/owner/repo/resolve/main/model.gguf'
base = r'D:\models'
final_name = base + r'\model.gguf'
tmp_name  = base + r'\model.dl'  # temp name avoids file locking

print('Downloading to temp...')
urllib.request.urlretrieve(url, tmp_name, context=ctx)
print(f'Downloaded: {os.path.getsize(tmp_name)} bytes')

# Rename with retry for Windows file locks
for i in range(10):
    try:
        if os.path.exists(final_name):
            os.remove(final_name)
        os.rename(tmp_name, final_name)
        print(f'Renamed to {final_name}')
        break
    except PermissionError as e:
        print(f'Retry {i+1}: {e}')
        time.sleep(3)

print('DONE')
```

Key design choices:
- **SSL disabled** (`check_hostname=False, verify_mode=ssl.CERT_NONE`) — hf-mirror CDN (xethub) has TLS version mismatches on embedded/legacy systems
- **Download to `.dl` temp name** — avoids Windows file-locking issues from previous interrupted downloads. Fresh files aren't locked.
- **Rename with retry** — handles transient locks (Defender scanning, Explorer thumbnails)

### 2. SCP to Windows

```bash
scp /tmp/dl_model.py "user@windows-ip:D:\\models\\dl.py"
```

### 3. Run via SSH (background)

```bash
ssh user@windows-ip "python D:\\models\\dl.py"
```

Run with `background=true` + `notify_on_complete=true` for async with notification.

### 4. Verify on completion

```bash
ssh user@windows-ip "powershell \"(Get-Item 'D:\\models\\model.gguf').Length\""
```

## Pitfalls

### SSH Quoting
- Single-quote Python strings (`print('DONE')`) break inside SSH single-quote wrapping
- Double-quote SSH commands with Python single quotes: `ssh host "python -c 'print(42)'"` works
- For multi-line scripts: ALWAYS SCP a `.py` file, NEVER inline via `python -c`

### Windows File Locking
- Even after `del /f /q`, file may be locked (Defender, indexer, Explorer)
- `tasklist | findstr curl` shows no process holding it
- Solution: **never write to the final name directly**. Always use a temp name, then rename.
- `MoveFileExW` with `MOVEFILE_DELAY_UNTIL_REBOOT` as last resort

### hf-mirror CDN Issues
- aria2c often fails: `SSL/TLS handshake failure: Error in the pull function`
- curl write errors on redirect chains
- Python `urllib.request.urlretrieve` with SSL disabled is most reliable
- `wget --no-check-certificate` works but slower on multi-connection

### Speed Expectations
- Python urllib single-threaded: ~10-17 MB/s over Wi-Fi
- 5.5 GB file → ~5-9 minutes
- No resume with urllib.urlretrieve — if interrupted, the `.dl` file is incomplete and must be deleted before retry

## Troubleshooting

### "PermissionError: file is in use" on os.remove()
```bash
# Use cmd.exe for reliable deletion
ssh user@windows "cmd /c \"del /f /q D:\\path\\to\\file\""
```

### Background process failed silently
Check the `.dl` temp file size:
```bash
ssh user@windows "powershell (Get-Item 'D:\\models\\model.dl').Length"
```
If it equals the expected total size, the download completed but rename failed. Try renaming manually.
