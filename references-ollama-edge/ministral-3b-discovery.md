# Ministral 3 3B — Discovery Notes (June 2026)

Session: Jetson Orin Nano Super, model evaluation for Hermes Agent core.

## Model Details

- **Developer**: Mistral AI (France, Dec 2025)
- **Architecture**: Ministral 3 — 3.4B language model + 0.4B Vision Encoder
- **License**: Apache 2.0
- **Context window**: 256K (theoretical)
- **Agentic features**: Native function calling, JSON outputting, strong system prompt adherence
- **Multilingual**: en, fr, es, de, it, pt, nl, zh, ja, ko, ar

## GGUF Availability (hf-mirror)

Repo: `bartowski/mistralai_Ministral-3-3B-Instruct-2512-GGUF`

| Quant | Size | Est. Speed (Nano Super) |
|---|---|---|
| Q4_K_M | 2.0 GB | ~15 tok/s |
| Q3_K_M | 1.7 GB | ~18 tok/s |
| IQ4_XS | 1.8 GB | ~17 tok/s |
| Q2_K | 1.4 GB | ~21 tok/s |

mmproj files available for vision:
- `mmproj-mistralai_Ministral-3-3B-Instruct-2512-f16.gguf` (0.8 GB)
- `mmproj-mistralai_Ministral-3-3B-Instruct-2512-bf16.gguf` (0.8 GB)

## Benchmarks vs Qwen3-4B (official Mistral data)

### Reasoning
| Benchmark | Ministral 3 3B | Qwen3-VL-4B-Thinking | Winner |
|---|---|---|---|
| AIME25 | **0.721** | 0.697 | Ministral |
| AIME24 | **0.775** | 0.729 | Ministral |
| GPQA Diamond | 0.534 | **0.601** | Qwen |
| LiveCodeBench | **0.548** | 0.513 | Ministral |

### Instruct
| Benchmark | Ministral 3 3B | Qwen3-VL-4B-Instruct | Winner |
|---|---|---|---|
| Arena Hard | 0.305 | **0.438** | Qwen |
| WildBench | **56.8** | **56.8** | Tie |
| MATH | 0.830 | **0.900** | Qwen |
| MM MTBench | 7.83 | **8.01** | Qwen |

### vs Qwen3-VL-2B
| Benchmark | Ministral 3 3B | Qwen3-2B | Improvement |
|---|---|---|---|
| Arena Hard | 0.305 | 0.163 | +87% |
| WildBench | 56.8 | 42.2 | +35% |
| MATH | 0.830 | 0.786 | Stronger |
| MTBench | 7.83 | 6.36 | Better |

## Key Takeaways

- **Better than Qwen2B across the board** (much smarter)
- **vs Qwen3.5-4B at 12 tok/s**: Ministral 3B estimated at 15-18 tok/s — 30-50% faster. Wins on reasoning, loses on instruct quality. The speed difference is meaningful for interactive agent use.
- **Vision**: Yes, with separate mmproj (0.8 GB). Total for vision = 1.7 + 0.8 = 2.5 GB — fits easily in 4GB carveout.
- **No built-in thinking mode**: Unlike Qwen3.5, Ministral is a standard instruct model. No hidden thinking token overhead. This is an advantage for speed — every token is output.

## Recommended Config for Hermes Agent

```
# Modelfile for Ministral 3B (text + agent)
FROM path/to/ministral-3B-Q3_K_M.gguf
PARAMETER num_ctx 32768
PARAMETER num_gpu 99
PARAMETER num_batch 256
PARAMETER temperature 0.1
PARAMETER stop <|im_start|>
PARAMETER stop <|im_end|>
```

For vision: add `ADAPTER /path/to/mmproj-f16.gguf` and add `images` field in API calls.
