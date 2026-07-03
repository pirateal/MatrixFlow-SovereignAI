# MatrixFlow SovereignAI — Models Guide

> Complete reference for all 33 installed Ollama models: specs, VRAM requirements, performance, and usage guidelines.

---

## Table of Contents

1. [Overview](#overview)
2. [Full Models Table](#full-models-table)
3. [Phase Assignment Logic](#phase-assignment-logic)
4. [VRAM Management](#vram-management)
5. [Model Performance Comparison](#model-performance-comparison)
6. [Embedding Models](#embedding-models)
7. [Specialty Models](#specialty-models)
8. [Adding New Models](#adding-new-models)

---

## Overview

MatrixFlow SovereignAI ships with **33 Ollama models** pre-installed, covering a comprehensive spectrum of AI capabilities:

| Category | Count | Examples |
|----------|-------|---------|
| Primary Expert Models (9 phases) | 9 | DeepSeek-R1, Gemma4, DeepSeek-Coder-V2 |
| Supplementary Generalists | 8 | Mistral 7B, Llama3 8B, Qwen2.5 7B/14B |
| Specialist Code Models | 5 | CodeLlama 13B, Qwen2.5-Coder 7B/14B, DeepSeek-Coder |
| Vision / Multimodal | 6 | LLaVA 13B, LLaVA-Llama3, BakLLaVA, Moondream |
| Small / Instruction Models | 3 | Phi3-Mini, Phi3-Medium, OpenHermes |
| Embedding Models | 2 | nomic-embed-text, mxbai-embed-large |

**Total disk usage**: approximately 180–200 GB across all 33 models.

---

## Full Models Table

| # | Model Name | Phase | Role | VRAM | Disk Size | Speed | Best For |
|---|-----------|-------|------|------|-----------|-------|---------|
| 1 | `deepseek-r1:8b` | 0 — Reasoning | Primary Expert | 6.0 GB | 4.9 GB | Medium | Multi-step reasoning, logic chains, deduction |
| 2 | `tinyllama:latest` | 1 — Fast | Primary Expert | 0.6 GB | 637 MB | Very Fast | Ultra-quick Q&A, autocomplete, low-latency tasks |
| 3 | `gemma4:latest` | 2 — Math/Science | Primary Expert | 9.6 GB | 9.6 GB | Slow | Equations, scientific reasoning, STEM problems |
| 4 | `deepseek-coder-v2:16b` | 3 — Code | Primary Expert | 9.0 GB | 8.9 GB | Medium | Code generation, debugging, RISC-V assembly |
| 5 | `mistral-nemo:latest` | 4 — Conversation | Primary Expert | 7.1 GB | 7.1 GB | Fast | Dialogue, explanation, general assistance |
| 6 | `llama3.1:8b` | 5 — Creative | Primary Expert | 5.0 GB | 4.7 GB | Fast | Creative writing, brainstorming, narratives |
| 7 | `phi4-mini:latest` | 6 — Instructions | Primary Expert | 2.4 GB | 2.5 GB | Very Fast | How-to guides, structured instructions, tutorials |
| 8 | `qwen2.5-vl:7b` | 7 — Multimodal | Primary Expert | 5.0 GB | 5.5 GB | Medium | Document analysis, charts, fine-grained vision |
| 9 | `llava:7b` | 8 — Vision | Primary Expert | 4.0 GB | 4.1 GB | Medium | General image description, screenshot analysis |
| 10 | `codellama:13b` | 3 — Code (backup) | Supplementary | 8.0 GB | 7.4 GB | Medium | Alternative code model; C/C++/Python |
| 11 | `mistral:7b` | 4 — Conversation (backup) | Supplementary | 4.5 GB | 4.1 GB | Fast | Lightweight conversation fallback |
| 12 | `llama3.2:3b` | 1 — Fast (backup) | Supplementary | 2.0 GB | 2.0 GB | Very Fast | Fast inference backup for Phase 1 |
| 13 | `llama3:8b` | 5 — Creative (backup) | Supplementary | 5.0 GB | 4.7 GB | Fast | Creative fallback |
| 14 | `qwen2.5:7b` | 4 — Conversation | Supplementary | 4.5 GB | 4.4 GB | Fast | Multilingual conversation |
| 15 | `qwen2.5:14b` | 2 — Math (backup) | Supplementary | 8.5 GB | 8.2 GB | Medium | Larger Qwen variant for harder math |
| 16 | `qwen2.5-coder:7b` | 3 — Code | Supplementary | 4.5 GB | 4.3 GB | Fast | Lightweight code assistant |
| 17 | `qwen2.5-coder:14b` | 3 — Code | Supplementary | 9.0 GB | 8.8 GB | Medium | Heavy-duty code generation |
| 18 | `phi3:mini` | 6 — Instructions (backup) | Supplementary | 2.0 GB | 2.2 GB | Very Fast | Instruction following backup |
| 19 | `phi3:medium` | 6 — Instructions | Supplementary | 9.0 GB | 7.9 GB | Medium | Higher quality instruction following |
| 20 | `gemma2:9b` | 2 — Math (backup) | Supplementary | 6.0 GB | 5.5 GB | Fast | Compact math/science model |
| 21 | `gemma2:27b` | 2 — Math | Supplementary | 16.5 GB* | 16.0 GB | Slow | Highest quality math (requires offloading) |
| 22 | `nomic-embed-text:latest` | N/A — Embedding | Embedding | 0.3 GB | 274 MB | Very Fast | RAG embeddings (768-dim) |
| 23 | `mxbai-embed-large:latest` | N/A — Embedding | Embedding | 0.5 GB | 670 MB | Fast | Higher quality RAG embeddings (1024-dim) |
| 24 | `llava:13b` | 8 — Vision (backup) | Vision | 8.0 GB | 8.0 GB | Slow | High-quality image analysis |
| 25 | `llava-llama3:latest` | 8 — Vision | Vision | 5.5 GB | 5.5 GB | Medium | LLaVA on Llama 3 backbone |
| 26 | `bakllava:latest` | 8 — Vision | Vision | 4.5 GB | 4.5 GB | Medium | Alternative vision model |
| 27 | `moondream:latest` | 8 — Vision | Vision | 1.7 GB | 1.7 GB | Very Fast | Ultra-lightweight vision; quick captions |
| 28 | `deepseek-coder:6.7b` | 3 — Code | Code Specialist | 4.0 GB | 3.8 GB | Fast | Lightweight DeepSeek code variant |
| 29 | `deepseek-coder:33b` | 3 — Code | Code Specialist | 19 GB* | 18.5 GB | Slow | Maximum quality code (requires offloading) |
| 30 | `neural-chat:7b` | 4 — Conversation | Supplementary | 4.5 GB | 4.1 GB | Fast | Intel-optimized chat model |
| 31 | `openhermes:latest` | 4 — Conversation | Supplementary | 4.5 GB | 4.1 GB | Fast | Instruction-tuned Mistral variant |
| 32 | `dolphin-mistral:latest` | 5 — Creative | Supplementary | 4.5 GB | 4.1 GB | Fast | Uncensored creative writing variant |
| 33 | `zephyr:latest` | 4 — Conversation | Supplementary | 4.5 GB | 4.1 GB | Fast | DPO-aligned helpful assistant |

> *Models marked with `*` exceed 12GB VRAM and require Ollama's CPU offloading. Performance will be significantly slower. Use only when quality is critical.

---

## Phase Assignment Logic

The MoE router assigns models to phases using a three-tier hierarchy:

```
Tier 1: Primary Expert
  → The designated champion model for this phase.
  → Loaded when routing confidence ≥ 0.6.

Tier 2: Supplementary (same phase)
  → Alternative model for the same phase.
  → Used when: primary model fails, VRAM is exhausted by another task,
    or the user explicitly requests the alternative.

Tier 3: Universal Fallback
  → Phase 4 (Mistral-Nemo) → Phase 1 (TinyLlama)
  → Used when all phase-specific models fail.
```

The assignment is configured in `config/models.yaml` and `config/router_config.yaml`.

---

## VRAM Management

### How Ollama Manages VRAM

Ollama automatically manages GPU memory:

- **Hot loading**: When a model is first called, Ollama loads it entirely into VRAM (or as much as possible, with remainder on CPU/RAM).
- **Keep-alive**: By default, Ollama keeps a model loaded in VRAM for 5 minutes after the last request, avoiding reload overhead for back-to-back queries to the same phase.
- **Auto-eviction**: When a new model is needed and VRAM is full, Ollama evicts the least-recently-used model.

### Recommended Loading Strategy for 12 GB VRAM

With 12 GB available, the optimal pattern is:

```
Single model active at a time (recommended for quality)
  → Phase 1 (TinyLlama, 0.6 GB) — always fits alongside anything
  → Phase 6 (Phi4-Mini, 2.4 GB) — lightweight, quick
  → Phase 8 (LLaVA 7B, 4 GB) — vision, fits easily
  → Phase 5 (Llama3.1 8B, 5 GB) — fits with 7 GB headroom
  → Phase 0 (DeepSeek-R1 8B, 6 GB) — fits with 6 GB headroom
  → Phase 4 (Mistral-Nemo 12B, 7 GB) — fits with 5 GB headroom
  → Phase 3 (DeepSeek-Coder-V2 16B, 9 GB) — tight fit, leaves 3 GB
  → Phase 2 (Gemma4, 9.6 GB) — tight fit, leaves 2.4 GB
```

### Check Current VRAM Usage

```powershell
# Real-time VRAM monitoring
nvidia-smi dmon -s m -d 1

# One-shot snapshot
nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader
```

### Adjust Keep-Alive Duration

In `.env`:
```
OLLAMA_KEEP_ALIVE=2m   # Reduce from 5m to free VRAM sooner
```

---

## Model Performance Comparison

| Model | Tokens/sec | First Token Latency | Quality Score* | VRAM Efficiency |
|-------|-----------|--------------------|-----------------|----|
| TinyLlama 1.1B | 120 t/s | 0.3 s | 5/10 | Excellent |
| Phi4-Mini 3.8B | 85 t/s | 0.5 s | 7/10 | Excellent |
| Moondream | 90 t/s | 0.4 s | 6/10 (vision) | Excellent |
| LLaVA 7B | 45 t/s | 1.2 s | 7/10 (vision) | Good |
| Llama3.1 8B | 55 t/s | 0.8 s | 7.5/10 | Good |
| DeepSeek-R1 8B | 48 t/s | 1.0 s | 8.5/10 | Good |
| Mistral-Nemo 12B | 35 t/s | 1.5 s | 8/10 | Fair |
| DeepSeek-Coder-V2 16B | 28 t/s | 2.1 s | 9/10 (code) | Fair |
| Gemma4 (9.6 GB) | 22 t/s | 2.5 s | 9/10 (math) | Fair |

> *Quality Score is subjective and domain-dependent. Code quality measured on HumanEval; math on MATH benchmark.

---

## Embedding Models

Two embedding models are installed for RAG:

### nomic-embed-text (Default)

- **Dimensions**: 768
- **VRAM**: ~300 MB
- **Speed**: ~100 ms/chunk on RTX 3060
- **Quality**: Excellent for code and technical text
- **Usage**: Default RAG embedding model

```python
import ollama
response = ollama.embeddings(
    model='nomic-embed-text',
    prompt='def chebyshev_route(x: float, n: int) -> float:'
)
embedding = response['embedding']  # List of 768 floats
```

### mxbai-embed-large (High Quality)

- **Dimensions**: 1024
- **VRAM**: ~500 MB
- **Speed**: ~150 ms/chunk on RTX 3060
- **Quality**: Higher quality for mixed text/code
- **Usage**: Switch to this in `config/rag_config.yaml` for better retrieval quality at the cost of slight speed reduction

---

## Specialty Models

### Vision Models

| Model | Resolution | Strengths | Weakness |
|-------|-----------|-----------|---------|
| `qwen2.5-vl:7b` | Up to 1792×1792 | Document analysis, OCR, charts | Slower than LLaVA |
| `llava:7b` | Up to 336×336 | General image description | Lower resolution |
| `llava:13b` | Up to 336×336 | Higher quality general vision | 8 GB VRAM |
| `llava-llama3` | Up to 336×336 | Better instruction following | Similar to llava:7b |
| `bakllava:latest` | Up to 336×336 | Creative image tasks | Less accurate |
| `moondream:latest` | Up to 378×378 | Ultra-fast captions | Very small context |

**Recommendation**: Use `qwen2.5-vl:7b` (Phase 7) for documents and diagrams. Use `llava:7b` (Phase 8) for general image questions.

### Code Models

| Model | Languages | Speciality |
|-------|----------|-----------|
| `deepseek-coder-v2:16b` | 100+ languages | Best overall code quality |
| `qwen2.5-coder:14b` | 40+ languages | Strong Python/JS; fast |
| `codellama:13b` | Python/C/Bash | Meta's official code model |
| `deepseek-coder:6.7b` | 100+ languages | Lightweight DeepSeek variant |
| `qwen2.5-coder:7b` | 40+ languages | Fast code completion |

**For RISC-V assembly**: `deepseek-coder-v2:16b` with RAG context from the MatrixFlow codebase gives the best results.

### Math Models

| Model | Benchmark | Notes |
|-------|---------|-------|
| `gemma4:latest` | MATH: ~85% | Primary math expert |
| `qwen2.5:14b` | MATH: ~80% | Backup math model |
| `gemma2:9b` | MATH: ~72% | Lightweight math |

---

## Adding New Models

To add a new model to the SovereignAI stack:

**Step 1: Pull the model from Ollama**
```powershell
ollama pull <model-name>
```

**Step 2: Add to the model registry**

Edit `config/models.yaml`:
```yaml
models:
  # ... existing models ...
  - id: "new-model:7b"
    phase: 3          # Assign to appropriate phase
    vram_gb: 4.5
    type: "supplementary"   # or "primary"
    description: "Description of what this model does"
```

**Step 3: Optionally assign as primary expert**

In `config/router_config.yaml`, update the phase's model field:
```yaml
phases:
  3:
    model: "new-model:7b"   # Replace old primary
```

**Step 4: Test with the router**
```powershell
python src/router/moe_router.py --phase 3 --query "Write a RISC-V function to add two registers"
```

**Step 5: Run benchmarks**
```powershell
python scripts/benchmark_router.py --phase 3
```
