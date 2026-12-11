# Qwen3-VL-2B Setup on Jetson Orin Nano Super

## Model Info
- **Base model**: Qwen3-VL-2B-Instruct (May 2026)
- **Architecture**: `qwen2_vl` (confirmed via GGUF metadata — contains vision encoder)
- **Source**: unsloth on hf-mirror
- **Quant**: Q4_K_M (~1.05 GB) + mmproj F16 (~782 MB)
- **Total GPU footprint**: ~1.8 GB (text + visual encoder)

## Why This Model
- Qwen3.5-4B-VL (2.07 GB + 642 MB mmproj = ~2.7 GB) is borderline on Jetson Orin's 3.5 GB NvMap quota
- Qwen3-VL-2B at ~1.8 GB total leaves 1.7 GB for compute buffers + KV cache
- Latest Qwen3 architecture — good vision quality for a 2B model
- text-only Qwen3.5-2B GGUF has **no vision encoder** (architecture `qwen3` not `qwen2_vl`)

## Download Issues
- **hf-mirror.com** → the `/resolve/main/` URL redirects to a xethub CDN
- **aria2c** can fail with `SSL/TLS handshake failure: Error in the pull function` on the redirected URL
- **Workaround**: Use `wget --no-check-certificate -c` instead of aria2c
- Alternative: try `curl -L -C - -o file.gguf <url>`
- The `?download=true` suffix helps some download tools

## GGUF Verification Commands

```bash
# Check architecture (look for qwen2_vl)
python3 -c "
import struct
with open('Qwen3-VL-2B-Instruct-Q4_K_M.gguf', 'rb') as f:
    f.read(4)  # magic
    struct.unpack('<I', f.read(4))  # version
    tensor_count = struct.unpack('<Q', f.read(8))[0]
    metadata_kv_count = struct.unpack('<Q', f.read(8))[0]
    for i in range(metadata_kv_count):
        key_len = struct.unpack('<Q', f.read(8))[0]
        key = f.read(key_len).decode('utf-8', errors='replace')
        val_type = struct.unpack('<I', f.read(8))[0]
        if val_type == 8:
            vlen = struct.unpack('<Q', f.read(8))[0]
            val = f.read(vlen).decode('utf-8', errors='replace')
            if key in ('general.architecture', 'general.name', 'general.type'):
                print(f'{key} = {val}')
        else:
            if val_type == 7:
                at, al = struct.unpack('<I Q', f.read(12))
                for _ in range(al):
                    f.seek(struct.unpack('<Q', f.read(8))[0], 1) if at == 8 else f.seek(4, 1)
            elif val_type in (4, 5): f.seek(4, 1)
            elif val_type in (6, 10): f.seek(8, 1)
            elif val_type == 0: pass
            elif val_type == 12: pass
            else: f.seek(8, 1)
    print(f'Tensors: {tensor_count}')
"
# Expected: general.architecture = qwen2_vl
```
