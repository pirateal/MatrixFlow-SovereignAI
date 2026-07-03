# MatrixFlow SovereignAI — Architecture

> A deep dive into the 5-layer sovereign AI stack, Chebyshev DNA routing, and the 9-phase Mixture of Experts system.

---

## Table of Contents

1. [5-Layer Stack Overview](#5-layer-stack-overview)
2. [Chebyshev DNA Routing](#chebyshev-dna-routing)
3. [9-Phase MoE Architecture](#9-phase-moe-architecture)
4. [Data Flow Diagram](#data-flow-diagram)
5. [Component Interaction](#component-interaction)
6. [MatrixFlow DNA Integration](#matrixflow-dna-integration)
7. [Fine-Tuning Integration](#fine-tuning-integration)
8. [RAG Integration](#rag-integration)
9. [Configuration Reference](#configuration-reference)

---

## 5-Layer Stack Overview

The SovereignAI stack is organized into five distinct horizontal layers. Every user query flows downward through these layers, and responses bubble back up.

```
╔══════════════════════════════════════════════════════════════════════╗
║                    MATRIXFLOW SOVEREIGNAI STACK                      ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  LAYER 5 — User Interfaces                                           ║
║  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌───────────┐  ║
║  │  CLI (REPL) │  │  Web UI     │  │  REST API   │  │ Voice I/O │  ║
║  │  (default)  │  │  (FastAPI)  │  │  :8080      │  │ Whisper + │  ║
║  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  │ Kokoro    │  ║
║         └────────────────┴─────────────────┴─────────┴─────┬─────┘  ║
╠═════════════════════════════════╤════════════════════════════╪═══════╣
║                                 │                            │       ║
║  LAYER 4 — MoE Router           │                            │       ║
║  ┌──────────────────────────────▼────────────────────────────▼─────┐ ║
║  │                  Chebyshev DNA Routing Engine                    │ ║
║  │  ┌─────────────┐  ┌────────────────┐  ┌──────────────────────┐  │ ║
║  │  │  Tokenizer  │→ │  DNA Encoder   │→ │  Phase Selector      │  │ ║
║  │  │  (tiktoken) │  │  (embed+norm)  │  │  (argmax Cheby coef) │  │ ║
║  │  └─────────────┘  └────────────────┘  └──────────────────────┘  │ ║
║  │              router/chebyshev.py · router/phase_selector.py      │ ║
║  └─────────────────────────────────────────────────────────────────┘ ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  LAYER 3 — Expert Models (Ollama)                                    ║
║  ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐            ║
║  │Phase 0 │ │Phase 1 │ │Phase 2 │ │Phase 3 │ │Phase 4 │  ...       ║
║  │Reason  │ │Fast    │ │Math    │ │Code    │ │Convo   │            ║
║  │DS-R1   │ │TinyLlm │ │Gemma4  │ │DS-Cdr  │ │Mistral │            ║
║  └────────┘ └────────┘ └────────┘ └────────┘ └────────┘            ║
║  ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐                        ║
║  │Phase 5 │ │Phase 6 │ │Phase 7 │ │Phase 8 │                        ║
║  │Create  │ │Instruct│ │Multimd │ │Vision  │                        ║
║  │Llama3.1│ │Phi4-Mn │ │Qwn2.5V │ │LLaVA   │                        ║
║  └────────┘ └────────┘ └────────┘ └────────┘                        ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  LAYER 2 — Knowledge Layer                                           ║
║  ┌─────────────────────┐  ┌──────────────────────────────────────┐  ║
║  │   ChromaDB          │  │  nomic-embed-text (via Ollama)       │  ║
║  │   (Persistent       │  │  768-dim embeddings, fully local     │  ║
║  │   Vector Store)     │  │  ~100ms/chunk on RTX 3060            │  ║
║  │   ./data/chroma_db/ │  └──────────────────────────────────────┘  ║
║  └─────────────────────┘                                             ║
║  ┌─────────────────────────────────────────────────────────────────┐ ║
║  │  MatrixFlow RISC-V Codebase Index (.py .c .S .h .md .yaml)     │ ║
║  └─────────────────────────────────────────────────────────────────┘ ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  LAYER 1 — Hardware                                                  ║
║  ┌───────────────────────────┐  ┌─────────────────────────────────┐  ║
║  │  RTX 3060 12GB VRAM       │  │  MatrixFlow RISC-V Supercomputer│  ║
║  │  CUDA 12.x                │  │  (future integration target)    │  ║
║  │  cuDNN, cuBLAS            │  │  Custom DNA scheduler           │  ║
║  └───────────────────────────┘  └─────────────────────────────────┘  ║
║  ┌───────────────────────────────────────────────────────────────┐   ║
║  │  Windows 11  ·  32 GB RAM  ·  NVMe SSD  ·  Ollama 0.31.1     │   ║
║  └───────────────────────────────────────────────────────────────┘   ║
╚══════════════════════════════════════════════════════════════════════╝
```

---

## Chebyshev DNA Routing

### Background

The routing engine is built around **Chebyshev polynomials of the first kind**, a family of orthogonal polynomials defined over the interval [-1, 1]:

```
T₀(x) = 1
T₁(x) = x
T₂(x) = 2x² − 1
T₃(x) = 4x³ − 3x
...
Tₙ(x) = cos(n · arccos(x))
```

Chebyshev polynomials have a crucial property: they are **optimally equioscillating**, meaning each polynomial is maximally "spread out" across its range. This makes them ideal for partitioning a continuous query-feature space into discrete, non-overlapping expert regions.

### What Is a "DNA Feature Vector"?

When a query arrives, it is processed into a **DNA feature vector** — a fixed-length numerical representation that captures the semantic signature of the query:

1. **Tokenization**: The query is tokenized using tiktoken (cl100k_base).
2. **Embedding**: The token IDs pass through a lightweight projection head (a learned linear layer, 256-dim).
3. **Normalization**: The projection is collapsed to a scalar `x` via L2-norm-then-mean, ensuring `x ∈ [-1, 1]`.

This scalar `x` is the query's "DNA coordinate" on the Chebyshev axis.

### Phase Selection via Chebyshev Coefficients

For each of the 9 phases (n = 0 to 8), the router computes:

```
score(phase n) = Tₙ(x) = cos(n · arccos(x))
```

The phase with the **highest score** receives the query. Because Chebyshev polynomials have distinct maxima at different points on [-1, 1], each query DNA coordinate naturally falls into one expert's territory.

### Why Deterministic?

Given the same query text, the DNA coordinate `x` is always identical (same tokenizer, same projection weights). Therefore, routing is **100% deterministic and reproducible** — the same query always goes to the same expert, enabling reliable debugging, auditing, and caching.

### Mathematical Properties That Matter

- **Orthogonality**: Phases are mathematically decoupled — routing to Phase 3 is independent of Phase 7.
- **Completeness**: The 9 Chebyshev polynomials span the full [-1, 1] query space with no gaps.
- **Equioscillation**: No single phase dominates. The router distributes queries evenly across experts over a large corpus.

---

## 9-Phase MoE Architecture

### What Is Mixture of Experts?

A **Mixture of Experts (MoE)** system is an ensemble where each query is handled by a specialist model (an "expert") rather than a single large generalist. Benefits include:

- **Speed**: Smaller specialist models run faster than a monolithic 70B model.
- **Quality**: Each expert is optimized for its domain.
- **VRAM efficiency**: Only one expert is active at a time on the 12GB GPU.
- **Modularity**: Experts can be swapped, fine-tuned, or upgraded independently.

### Phase Selection Algorithm (Pseudocode)

```
function route_query(query, images=None):

    # Step 1: Keyword override check (fast path)
    if any keyword in PHASE_KEYWORDS[phase] matches query:
        return forced_phase

    # Step 2: Image detection (modality override)
    if images is not None:
        if image_is_document(images):
            return PHASE_7  # Qwen2.5-VL for documents
        else:
            return PHASE_8  # LLaVA for general vision

    # Step 3: Chebyshev DNA routing (main path)
    x = encode_query_to_dna(query)
    scores = [chebyshev_T(n, x) for n in range(9)]
    best_phase = argmax(scores)
    confidence = max(scores)

    # Step 4: Low-confidence fallback
    if confidence < CONFIDENCE_THRESHOLD (0.6):
        best_phase = PHASE_4  # Conversation (safest generalist)

    # Step 5: Execute
    response = call_ollama(PHASE_MODELS[best_phase], query)

    # Step 6: Log for learning
    log_routing_decision(query_hash, best_phase, confidence)

    return response
```

### Cascade / Fallback Logic

If the primary expert fails (model not loaded, timeout, or OOM):

```
Primary Expert (Phase N)
    → Fallback 1: Phase 4 (Mistral-Nemo — robust generalist)
        → Fallback 2: Phase 1 (TinyLlama — always fits in VRAM)
            → Error: Return structured error response
```

### Load Balancing

Because only one model is active in Ollama's VRAM at a time, the router tracks **last-used model** and avoids unnecessary model swaps. If two consecutive queries go to the same phase, Ollama's model is already hot in VRAM — no reload cost.

---

## Data Flow Diagram

```
User Input (text / image / audio)
│
├── [Audio] Whisper STT ──────────────────────┐
│                                              │
└── [Text / Transcription]                    │
         │                                    │
         ▼                                    │
   ┌─────────────┐                            │
   │  Tokenizer  │ (tiktoken cl100k_base)      │
   └──────┬──────┘                            │
          │                                   │
          ▼                                   │
   ┌──────────────┐                           │
   │  DNA Encoder │ (linear proj → scalar x)  │
   └──────┬───────┘                           │
          │                                   │
          ▼                                   │
   ┌─────────────────────────┐                │
   │  Chebyshev Router       │                │
   │  score_n = cos(n·acos(x))│               │
   │  best = argmax(scores)  │                │
   └──────────┬──────────────┘                │
              │                               │
              ▼                               │
   ┌──────────────────────┐                   │
   │  Phase Selector      │ ◄─────────────────┘
   │  (+ keyword override │   (image → Ph7/8)
   │   + confidence check)│
   └──────────┬───────────┘
              │
              ▼
   ┌──────────────────────────────────────┐
   │  RAG Augmentation (if enabled)       │
   │  Query → nomic-embed-text → ChromaDB │
   │  → Top-5 chunks → Inject into prompt │
   └──────────┬───────────────────────────┘
              │
              ▼
   ┌──────────────────────┐
   │  Expert Model        │
   │  (Ollama API call)   │
   │  Phase N → Model X   │
   └──────────┬───────────┘
              │
              ▼
   ┌──────────────────────┐
   │  Response            │
   │  + source citations  │
   │  + confidence score  │
   └──────────┬───────────┘
              │
              ├── [TTS enabled] → Kokoro TTS → Audio output
              │
              └── [CLI / API / Web UI] → User
```

---

## Component Interaction

| Component | Role | Communicates With |
|-----------|------|------------------|
| `moe_router.py` | Main entry point, orchestrates routing | All components |
| `chebyshev.py` | Computes DNA coordinate and Chebyshev scores | `phase_selector.py` |
| `phase_selector.py` | Selects expert phase, handles fallback | `chebyshev.py`, Ollama API |
| `indexer.py` | Chunks and embeds the codebase | ChromaDB, Ollama (nomic) |
| `retriever.py` | Similarity search for RAG | ChromaDB |
| `augmenter.py` | Injects retrieved chunks into prompt | `retriever.py`, `phase_selector.py` |
| `vision.py` | Handles image encoding and routing | Ollama (LLaVA, Qwen2.5-VL) |
| `stt.py` | Whisper transcription | Whisper model, `moe_router.py` |
| `tts.py` | Kokoro speech synthesis | Kokoro engine, audio output |
| `feedback.py` | Collects user feedback, updates routing weights | `chebyshev.py`, `router_log.jsonl` |
| `logger.py` | Structured audit logging | `audit_logs/` directory |
| `vram_monitor.py` | Tracks GPU memory usage | nvidia-smi, `moe_router.py` |
| ChromaDB | Persistent vector store | `indexer.py`, `retriever.py` |
| Ollama | Local model serving (all 33 models) | `phase_selector.py`, `vision.py` |

---

## MatrixFlow DNA Integration

The **MatrixFlow RISC-V Supercomputer** project (`../MatrixFlow-RISCV-Supercomputer`) uses a "DNA scheduling" concept where workloads are mapped to compute nodes via polynomial hash functions. Each workload carries a "DNA signature" — a compact vector encoding its computational characteristics (memory access pattern, instruction mix, parallelism degree).

SovereignAI directly extends this concept:

| MatrixFlow Concept | SovereignAI Equivalent |
|--------------------|------------------------|
| Workload DNA signature | Query DNA feature vector |
| Polynomial hash routing | Chebyshev polynomial phase selection |
| Compute node (RISC-V core) | Expert model (Ollama instance) |
| DNA scheduler | MoE Router (`moe_router.py`) |
| Node capability vector | Phase capability descriptor (`models.yaml`) |

The key insight from MatrixFlow: **deterministic polynomial routing is more predictable and auditable than learned attention-based routing.** Attention-based MoE routers (as in Mixtral) are opaque — you cannot easily explain why a query was routed to a given expert. Chebyshev routing is fully explainable: the routing is a mathematical function of the query's DNA coordinate.

---

## Fine-Tuning Integration

QLoRA fine-tuning (via Unsloth) integrates into the architecture at Layer 3:

```
Fine-Tuning Pipeline (offline)
│
├── fine_tuning/build_dataset.py
│     → Extracts .py .c .S .md from MatrixFlow codebase
│     → Converts to Alpaca instruction format
│     → Output: data/training/matrixflow_dataset.jsonl
│
├── fine_tuning/unsloth_train.py
│     → Loads base model (e.g., DeepSeek-Coder-V2 16B)
│     → Applies QLoRA adapters (rank=16, alpha=32)
│     → Trains on dataset (1-3 hours on RTX 3060)
│     → Output: fine_tuning/checkpoints/matrixflow-expert/
│
├── fine_tuning/export_gguf.py
│     → Converts checkpoint to GGUF (Q4_K_M quantization)
│     → Output: models/matrixflow-expert-q4km.gguf
│
└── ollama create matrixflow-expert -f models/matrixflow-expert.Modelfile
      → Registers fine-tuned model in Ollama
      → Available as a drop-in replacement for Phase 3 (Code)
         or a new Phase 9 (MatrixFlow Expert)
```

---

## RAG Integration

ChromaDB and nomic-embed-text sit in **Layer 2** and are consulted before every query reaches a Layer 3 expert:

```
config/rag_config.yaml controls:
  - rag_enabled_phases: [0, 2, 3, 6]   # Which phases get RAG context
  - top_k: 5                            # Chunks retrieved per query
  - chunk_size: 512                     # Characters per chunk
  - chunk_overlap: 64                   # Overlap between chunks
  - embedding_model: nomic-embed-text   # Ollama embedding model
  - db_path: ./data/chroma_db           # ChromaDB persistent path
  - collection_name: matrixflow_codebase
```

RAG is **disabled for Phase 5 (Creative)** and **Phase 4 (Conversation)** to avoid grounding creative outputs in code context, which would constrain the model's generative freedom.

---

## Configuration Reference

### `config/router_config.yaml`

```yaml
# MatrixFlow SovereignAI — Router Configuration
router:
  ollama_host: "http://127.0.0.1:11434"
  confidence_threshold: 0.6
  default_fallback_phase: 4
  enable_keyword_override: true
  enable_feedback_learning: true
  log_path: "./data/audit_logs/router_log.jsonl"

phases:
  0:
    name: "Reasoning"
    model: "deepseek-r1:8b"
    trigger_keywords: ["think", "reason", "analyze", "deduce", "infer"]
    chebyshev_n: 0
  1:
    name: "Fast"
    model: "tinyllama:latest"
    trigger_keywords: ["quick", "fast", "brief", "tldr", "short"]
    chebyshev_n: 1
  2:
    name: "Math_Science"
    model: "gemma4:latest"
    trigger_keywords: ["calculate", "equation", "formula", "physics", "math"]
    chebyshev_n: 2
  3:
    name: "Code"
    model: "deepseek-coder-v2:16b"
    trigger_keywords: ["code", "function", "debug", "python", "c++", "risc-v"]
    chebyshev_n: 3
  4:
    name: "Conversation"
    model: "mistral-nemo:latest"
    trigger_keywords: ["chat", "talk", "discuss", "explain", "help"]
    chebyshev_n: 4
  5:
    name: "Creative"
    model: "llama3.1:8b"
    trigger_keywords: ["write", "story", "poem", "creative", "imagine"]
    chebyshev_n: 5
  6:
    name: "Instructions"
    model: "phi4-mini:latest"
    trigger_keywords: ["how to", "steps", "guide", "instructions", "tutorial"]
    chebyshev_n: 6
  7:
    name: "Multimodal"
    model: "qwen2.5-vl:7b"
    trigger_keywords: []
    chebyshev_n: 7
    image_trigger: true
    image_type: "document"
  8:
    name: "Vision"
    model: "llava:7b"
    trigger_keywords: []
    chebyshev_n: 8
    image_trigger: true
    image_type: "general"
```

### `config/models.yaml`

```yaml
# Full model registry — all 33 installed models
models:
  - id: "deepseek-r1:8b"
    phase: 0
    vram_gb: 6.0
    type: "primary"
  - id: "tinyllama:latest"
    phase: 1
    vram_gb: 0.6
    type: "primary"
  # ... (see MODELS_GUIDE.md for full list)
```

### `config/rag_config.yaml`

```yaml
rag:
  enabled: true
  enabled_phases: [0, 2, 3, 6]
  embedding_model: "nomic-embed-text"
  db_path: "./data/chroma_db"
  collection_name: "matrixflow_codebase"
  top_k: 5
  chunk_size: 512
  chunk_overlap: 64
  similarity_metric: "cosine"
  min_similarity_threshold: 0.7
```
