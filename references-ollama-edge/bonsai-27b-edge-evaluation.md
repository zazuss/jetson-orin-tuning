# Bonsai 27B — Edge Deployment Evaluation

## Overview

Bonsai 27B is PrismML's flagship 1-bit/ternary model, based on Qwen3.6 27B. It's the first 27B-class model that fits on a phone, using extreme quantization (1-bit or ternary) across all weights.

**Launch date:** July 14, 2026 · **License:** Apache 2.0

## Variants & File Sizes

| Variant | Format | Disk | Effective Bits/W | Est. RAM Need | Suitability |
|---------|--------|:----:|:-----------------:|:------------:|:-----------:|
| Ternary (1.58-bit) Q2_0 | GGUF | **6.66 GiB** | 1.71 | ~8-9 GiB | Laptop/desktop quality |
| 1-bit Q1_0 | GGUF | **3.53 GiB** | 1.125 | ~4.5-5 GiB | Phone/edge (Jetson Orin 8GB) |

Both variants include a separate **mmproj (~0.9 GiB)** for vision input.

## Jetson Orin Nano (8GB) Feasibility

**1-bit (Q1_0) at 3.53 GiB** is the only variant that fits in the Orin's ~4GB GPU carveout:
- Model weights: ~3.53 GiB (within carveout)
- KV cache (q4_0, 4K): ~18 MiB (negligible)
- Compute buffers: ~500-800 MiB
- **Total: ~4.0-4.3 GiB** — borderline but possible with `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`
- At larger contexts (16K+), unified memory will be essential

**Ternary (6.66 GiB)** is too large for Orin Nano's carveout. Only possible with full unified memory spill to system RAM — likely very slow.

## Quality Loss vs Qwen3.6 27B (FP16 Baseline)

From PrismML's blog post (15-benchmark suite, thinking mode enabled):

| Category | FP16 Baseline | Ternary (1.58-bit) | **1-bit** |
|:---------|:------------:|:------------------:|:---------:|
| Math (GSM8K, MATH-500, AIME25/26) | 95.3 | 93.4 (**-2%**) | 91.7 (**-3.8%**) |
| Coding (HumanEval+, MBPP+, LiveCodeBench) | 88.7 | 86.0 (**-3%**) | 81.9 (**-7.7%**) |
| Agentic/Tool Calling (BFCL v3, TauBench) | 80.0 | 74.0 (**-7.5%**) | **66.0 (-17.5%)** |
| Instruction Following (IFEval, IFBench) | 78.4 | 71.8 (**-8.4%**) | **65.8 (-16%)** |
| Knowledge/STEM (MMLU-Redux, MuSR) | 83.1 | 77.0 (**-7.3%**) | 73.4 (**-11.7%**) |
| Vision (MMMU Pro, OCRBench) | 72.6 | 65.2 (**-10%**) | **59.6 (-18%)** |
| **Overall (15 benchmarks)** | **85.0** | **80.5 (95%)** | **76.1 (90%)** |

### Key Takeaways for Orin Deployment

- **Math/coding are nearly untouched** even at 1-bit — best for technical reasoning
- **Tool calling drops 17.5%** at 1-bit — notable for agentic workloads
- **Vision drops 18%** — the mmproj is at 4-bit not 1-bit, but the language backbone's degradation compounds
- **Ternary retains 95%** overall but won't fit Orin Nano. Use 1-bit and accept the ~10% quality gap
- **Hermes integration** is documented (PrismML docs have a dedicated Hermes integration page)
- **Speed reference:** RTX 5090 achieves 163 tok/s (1-bit), 134 tok/s (ternary). Orin Nano estimate: ~5-15 tok/s depending on memory configuration

## Download

Hugging Face repos on hf-mirror (use curl/wget with --no-check-certificate):

- `prism-ml/Bonsai-27B-gguf` — 1-bit Q1_0 (3.53 GiB)
- `prism-ml/Ternary-Bonsai-27B-gguf` — Ternary Q2_0 (6.66 GiB)
- Each also has mmproj for vision (+0.9 GiB)

## Reference

- Blog: https://prismml.com/news/bonsai-27b
- Docs: https://docs.prismml.com/models/bonsai-27b
- Whitepaper: linked from blog post
