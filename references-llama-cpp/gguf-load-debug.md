# Debugging GGUF Model Loading in llama.cpp

Model loading failures in llama.cpp are usually one of a few recurring patterns. This guide covers how to diagnose and fix them by reading the GGUF metadata and the model source code together.

## Diagnostic Loop

```
1. Report says: "tensor X has wrong shape; expected A, got B"
            or: "key Y has wrong array length; expected N, got M"

2. Load GGUF metadata with Python struct parser (see troubleshooting.md)

3. Find the failing model loader .cpp in src/models/

4. Compare: what does the GGUF say vs. what does the code expect?

5. Fix the code, rebuild the target, retry
```

## Pattern 1: Rope dimension_sections Mismatch

**Error (Variant A)**: `key qwen35.rope.dimension_sections has wrong array length; expected 4, got 3`

**Error (Variant B)**: `key qwen35.rope.dimension_sections has wrong array length; expected 3, got 4`

**Cause**: The model loader hardcodes an array length that doesn't match the GGUF. The direction of mismatch depends on which llama.cpp version and which model you're using.

**GGUF metadata tells you**: find `*.rope.dimension_sections` — count the values.

**Fix**: In `src/models/<arch>.cpp`, find the `get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, ...)` call and change the hardcoded length to match the GGUF.

**Variant A** — older llama.cpp (≤v139) loading a newer unsloth export:
```
GGUF:    qwen35.rope.dimension_sections = [11, 11, 10]          (3 values — Qwen3.5 4B)
Older code (qwen35.cpp):
  ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);
                                                                              ^
Fix: change 4 -> 3
```

**Variant B** — even newer unsloth exports (Qwen3.5-2B, post-June 2026 GGUF format change):
```
GGUF:    qwen35.rope.dimension_sections = [11, 11, 10, 10]     (4 values — Qwen3.5 2B)
Newer code (qwen35.cpp in v139):
  ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 3, true);
                                                                              ^
Fix: change 3 -> 4
```

**Why the divergence**: Large Qwen3.5 variants (235B MoE with MTP heads) use 4 sections. Small variants (4B, 2B) have historically used 3. However, newer unsloth GGUFs for **Qwen3.5-2B** now export 4 sections (matching the MoE format), while older builds pre-June 2026 expect 3. The fix direction depends on your llama.cpp version and the exact GGUF source.

**How to tell which variant you have**: Read the error message. If it says `expected 4, got 3`, the code is too optimistic (expects MoE 4-section format but model has 3). If it says `expected 3, got 4`, the code is too conservative (expects the old 3-section format but the GGUF has 4). Either way, the fix is the same — align the hardcoded `get_key_or_arr` count with what the GGUF actually contains.

**How to rebuild**:
```bash
cmake --build build --target llama-server -j$(nproc)
# Or just: cmake --build build -j$(nproc)
```

## Pattern 2: Tensor Shape Mismatch (QKV Dimension)

**Error**: `tensor 'blk.3.attn_k.weight' has wrong shape; expected 2560, 0, got 2560, 1024, 1, 1`

**Cause**: The K projection's expected dimension comes from `n_embd_k_gqa`, which is captured ONCE by the `LLAMA_LOAD_LOCALS` macro using **layer 0**'s KV head count. If layer 0 is a recurrent/SSM layer (head_count_kv = 0), this makes `n_embd_k_gqa = 0`, which is then used for ALL layers.

**Diagnosis**:
1. Read GGUF: find `*.attention.head_count_kv` — is it a per-layer array?
2. Check `*.attention.key_length` — this is `n_embd_head_k` (NOT `rope.dimension_count`!)
3. Check `src/llama-model.h` — `LLAMA_LOAD_LOCALS` captures `n_embd_k_gqa = hparams.n_embd_k_gqa()` (layer 0)
4. Compare: actual K weight `ne[1]` vs `n_embd_head_k * head_count_kv(il)` for the failing layer

**Pitfall: n_embd_head_k ≠ n_rot**. Don't assume head dim = RoPE dim count. Qwen3.5 has `key_length = 256` (head dim) but `rope.dimension_count = 64` (only 64 of 256 dims get RoPE). The remaining 192 dims pass through unrotated.

Example — Qwen3.5 4B:
```
GGUF key_length:         256  (= n_embd_head_k) ✓
GGUF rope.dimension_count: 64  (= n_rot)         ✓
GGUF head_count_kv: [0,0,0,4, 0,0,0,4, ...]     ✓
Actual K weight: [2560, 1024] = [2560, 4 × 256]  ✓ matches!
Expected but got 0:  n_embd_k_gqa(0) = 256 × 0 = 0  ← the trap
```

The GGUF metadata is **correct** — the bug is in the code using layer 0's value.

**Fix**: Use per-layer GQA dimensions instead of the LLAMA_LOAD_LOCALS global:

```cpp
// BAD — uses layer-0 n_embd_k_gqa for ALL layers:
// const int64_t n_embd_k_gqa = hparams.n_embd_k_gqa();  // from LLAMA_LOAD_LOCALS
create_tensor_qkv(layer, il, n_embd, ..., n_embd_k_gqa, n_embd_v_gqa, flags);

// GOOD — uses per-layer dimension:
create_tensor_qkv(layer, il, n_embd, ..., hparams.n_embd_k_gqa(il), hparams.n_embd_v_gqa(il), flags);
```

## Pattern 3: The LLAMA_LOAD_LOCALS Trap

**Problem**: The `LLAMA_LOAD_LOCALS` macro (in `src/llama-model.h`) captures these as **layer-0-only** values:

```cpp
#define LLAMA_LOAD_LOCALS \
    const int64_t n_embd_k_gqa = hparams.n_embd_k_gqa();   // uses layer 0!
    const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa();   // uses layer 0!
    const int64_t n_head_kv    = hparams.n_head_kv();       // uses layer 0!
```

When layer 0 is a recurrent/SSM layer (like in Qwen3.5, Granite-Hybrid, etc.), its `head_count_kv` is 0, making `n_embd_k_gqa = 0`. This then gets passed to `create_tensor_qkv()` for **every** layer, including full-attention layers that need a different value.

**Detection**: Look for models that use `create_tensor_qkv` with `n_embd_k_gqa` (from LLAMA_LOAD_LOCALS) for all layers, but have per-layer `head_count_kv` arrays.

**Models that handle this correctly** (reference for fixes):
- `granite-hybrid.cpp`: uses `n_embd_k_gqa_i` (per-layer) explicitly
- `nemotron-h.cpp`: same pattern
- `step35.cpp`: similar per-layer pattern

## Pattern 4: VL GGUF with Text-Only Handler

**Error**: `done_getting_tensors: wrong number of tensors; expected <N>, got <M>` where `M < N`

**Cause**: The GGUF contains vision tensors (from a Vision-Language model), but the model handler is text-only. The handler only loads ~half the tensors; the rest belong to the vision encoder sub-architecture.

**Diagnosis**:
1. Check GGUF metadata for vision keys: `*.vision.block_count`, `*.vision.embedding_length`, `*.vision.patch_size`, `*.vision_start_token_id`
2. If present, this GGUF bundles both text backbone + vision encoder tensors
3. The text handler loads only its own tensors and leaves vision tensors unclaimed

**GGUF signatures of a VL model** (from real Qwen3.5-4B Q4_K_M):
```
qwen35.vision.block_count: 24
qwen35.vision.embedding_length: 1024
qwen35.vision.patch_size: 16
qwen35.vision_start_token_id: 248053
qwen35.vision_end_token_id: 248054
qwen35.image_token_id: 248056
```

**Fix**: Change `ml.done_getting_tensors()` to `ml.done_getting_tensors(true)` in `src/llama-model.cpp` (`load_all_tensors` method). This enables partial load — unclaimed tensors are logged as "rest belong to a sibling model" instead of throwing.

```cpp
// Before (strict — crashes on VL GGUFs):
ml.done_getting_tensors();

// After (allows partial — logs warning instead):
ml.done_getting_tensors(true);
```

**Trade-off**: Changing the global call affects ALL architectures. This is generally safe (same GGUF architecture = shared tensor namespace; extra tensors genuinely belong to a sibling sub-model). But it means other models won't crash on mismatched tensor counts, which could hide real errors during development.

## Pattern 5: Graph-Building Assertion After Loading Succeeds

**Error**: `GGML_ASSERT(ggml_nelements(a) == ne0*ne1*ne2) failed` at `ggml.c:XXXX`

**Cause**: The model loaded successfully (all tensor shapes matched), but the compute graph builder computes mismatched shapes during inference graph construction. This is deeper than loading — the graph code has a dimension mismatch.

**Diagnosis**:
1. The error is in `ggml.c` or a model-specific graph builder, not in the loader
2. Occurs after the "partial load" message or "model loaded" message
3. Usually in `build_arch_graph()` → `build_layer_attn()` / `build_layer_attn_linear()` etc.

**Typical triggers**:
- Recurrent/linear attention (gated delta net) graph code has hardcoded dimension assumptions that don't match the actual model
- The graph builder was written for one model size (e.g., 235B) but used for another (e.g., 4B)
- Vision encoder graph code is missing from a text-only handler (VL GGUF + text handler = graph builder never sees vision tensors)

**This is a deeper compatibility gap** — unlike loading errors, there's no simple parameter change to fix it. Options:
- Port the full graph builder from upstream (if fork is behind)
- Use a different model handler (ollama, mainline llama.cpp)
- Find a non-VL version of the same GGUF

**Known instance**: TurboQuant fork's Qwen3.5 graph code hits this assertion on Qwen3.5 4B VL GGUF after loading succeeds. The root cause is the fork being behind upstream, missing the full Qwen3.5 graph implementation.

Model architecture handlers live in `src/models/<arch>.cpp`. The architecture name comes from the GGUF's `general.architecture` key.

| GGUF Architecture | Source File |
|---|---|
| `llama` | `src/models/llama.cpp` |
| `qwen2` | `src/models/qwen2.cpp` |
| `qwen3` | `src/models/qwen3.cpp` |
| `qwen35` | `src/models/qwen35.cpp` |
| `qwen35moe` | `src/models/qwen35moe.cpp` |
| `qwen3vl` | `src/models/qwen3vl.cpp` |

Search pattern:
```bash
grep -n "dimension_sections\|head_count_kv\|load_arch_hparams" src/models/<arch>.cpp
```

## Quick GGUF Metadata Query (Python)

For small GGUF metadata extraction (avoiding the full `gguf` Python library, which is slow on Jetson arm64):

```python
import struct

def read_gguf_header(filepath, quick=True):
    """Return dict of KV metadata from GGUF header.
    
    quick=True: skip string arrays (like tokenizer.ggml.merges which has 
    150k+ items and consumes ~900MB). Set quick=False only for small GGUFs
    or when you specifically need string array contents.
    """
    sizes = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    result = {}
    with open(filepath, 'rb') as f:
        f.read(4)            # magic
        version = struct.unpack('<I', f.read(4))[0]
        n_tensors = struct.unpack('<Q', f.read(8))[0]
        n_kv = struct.unpack('<Q', f.read(8))[0]
        result['_tensors'] = n_tensors

        for _ in range(n_kv):
            key_len = struct.unpack('<Q' if version >= 2 else '<I', f.read(8 if version >= 2 else 4))[0]
            key = f.read(key_len).decode('utf-8')
            typ = struct.unpack('<I', f.read(4))[0]
            
            # Skip string arrays in quick mode to avoid OOM
            if quick and typ == 9:
                arr_type = struct.unpack('<I', f.read(4))[0]
                arr_len = struct.unpack('<Q', f.read(8))[0]
                if arr_type == 8:
                    for _ in range(arr_len):  # skip string elements
                        slen = struct.unpack('<Q', f.read(8))[0]
                        f.seek(slen, 1)
                else:
                    esize = sizes.get(arr_type, 4)
                    f.seek(esize * arr_len, 1)
                continue
            
            if typ == 8:   # string
                slen = struct.unpack('<Q', f.read(8))[0]
                result[key] = f.read(slen).decode('utf-8')
            elif typ == 9:  # array
                arr_type = struct.unpack('<I', f.read(4))[0]
                arr_len = struct.unpack('<Q', f.read(8))[0]
                if arr_type == 8:
                    vals = []
                    for _ in range(arr_len):
                        slen = struct.unpack('<Q', f.read(8))[0]
                        vals.append(f.read(slen).decode('utf-8'))
                    result[key] = vals
                else:
                    esize = sizes.get(arr_type, 4)
                    raw = f.read(esize * arr_len)
                    if arr_type in (4, 5, 10, 11):
                        fmt = '<' + {4:'I',5:'i',10:'Q',11:'q',6:'f',12:'d'}.get(arr_type,'I')
                        result[key] = [struct.unpack(fmt, raw[i*esize:(i+1)*esize])[0] for i in range(arr_len)]
                    elif arr_type in (0, 1, 2, 3):
                        result[key] = list(raw)
            elif typ in sizes:
                fmt = {4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d',0:'B',1:'b',2:'H',3:'h'}
                result[key] = struct.unpack(fmt[typ], f.read(sizes[typ]))[0]
    return result

md = read_gguf_header("model.gguf")
arch = md.get("general.architecture")
print(f"Architecture: {arch}")
print(f"Rope sections: {md.get(f'{arch}.rope.dimension_sections')}")
print(f"Head count KV: {md.get(f'{arch}.attention.head_count_kv')}")
print(f"Key length: {md.get(f'{arch}.attention.key_length')}")
print(f"Vision blocks: {md.get(f'{arch}.vision.block_count', 'none')}")
```

## Rebuilding After Fix

```bash
# Fast — rebuild only changed model .cpp
cmake --build build --target llama -j$(nproc)

# Full server rebuild (links the model)
cmake --build build --target llama-server -j$(nproc)

# Full build (if deps changed)
cmake --build build -j$(nproc)
```

Use `-j$(nproc)` on Jetson — builds are slow enough already.

## Key GGUF Metadata Keys for Diagnostics

| Key | What to Check | Typical Mismatch |
|---|---|---|
| `*.rope.dimension_sections` | Array length vs. code's hardcoded `n` | Turboquant expects 4, 4B model has 3 |
| `*.attention.head_count_kv` | Single value vs. per-layer array | Array values can be 0 for recurrent layers |
| `*.attention.head_count` | Matches n_head in code | — |
| `*.attention.key_length` | Per-head K dimension (`n_embd_head_k`) | **Not the same as rope.dimension_count!** |
| `*.attention.value_length` | Per-head V dimension (`n_embd_head_v`) | Usually same as key_length |
| `*.ssm.*` | Present = hybrid attention/SSM arch | Means layer 0 is NOT standard attention |
| `*.ssm.conv_kernel` | Conv1d kernel size for SSM | — |
| `*.ssm.inner_size` | Gated delta net inner dim | — |
| `*.ssm.state_size` | State dimension (= head_k_dim) | — |
| `*.ssm.group_count` | Number of K heads (= n_group) | — |
| `*.ssm.time_step_rank` | Number of V heads (= n_v_heads / dt_rank) | — |
| `*.full_attention_interval` | Spacing of full-attn layers | Qwen3.5: every 4th layer |
| `*.block_count` | Number of layers | Should match `n_layer` in code |
| `*.embedding_length` | Hidden dim | Must match `n_embd` |
| `*.vision.block_count` | Number of vision encoder blocks | Present = VL GGUF with extra tensors |
| `*.vision.embedding_length` | Vision encoder hidden dim | — |
| `*.vision_start_token_id` | Vision start token | — |
