# MatrixFlow SovereignAI

![Status](https://img.shields.io/badge/Status-READY-brightgreen)
![Ollama](https://img.shields.io/badge/Ollama-0.31.1-blue)
![Python](https://img.shields.io/badge/Python-3.14-blue)
![CUDA](https://img.shields.io/badge/CUDA-12.x-green)
![Privacy](https://img.shields.io/badge/Privacy-100%25_Local-purple)
![Models](https://img.shields.io/badge/Models-33_Installed-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

> **Your sovereign, private, local AI stack — built on MatrixFlow RISC-V supercomputer infrastructure.**

---

## What Is MatrixFlow SovereignAI?

MatrixFlow SovereignAI is a **fully offline, zero-telemetry, privacy-first AI assistant stack** designed to run entirely on your own hardware. It layers a sophisticated 9-phase Mixture of Experts (MoE) router — powered by a novel **Chebyshev DNA routing algorithm** — on top of 33 locally-installed Ollama models, giving you the intelligence of a full AI lab without sending a single byte to the cloud.

This project is a direct extension of the **MatrixFlow RISC-V Supercomputer** project. It uses MatrixFlow's DNA scheduling concept to deterministically route queries to the most capable expert model for any given task. Your proprietary code, your training data, your conversations — they never leave your machine.

### Why Local, Sovereign AI?

- **Privacy**: No cloud provider reads your queries, your code, or your ideas.
- **Cost**: Zero per-token fees. Once installed, inference costs only electricity.
- **Control**: You own the weights. You fine-tune them. You decide what runs.
- **Compliance**: GDPR, HIPAA, and IP protection by design — data stays on-premises.
- **Speed**: No network round trips. Response latency is GPU-bound only.
- **Customisation**: Fine-tune on your own codebase with QLoRA in 1–3 hours.

---

## ⚡ Quick Start

Three commands to get the router running:

```powershell
# 1. Clone the repository
git clone https://github.com/yourname/MatrixFlow-SovereignAI.git
cd MatrixFlow-SovereignAI

# 2. Install all dependencies
pip install -r requirements.txt

# 3. Start the MoE router
python src/router/moe_router.py --interactive
```

> **Prerequisite**: Ollama must be running (`ollama serve`) and Python 3.14 must be installed. See [SETUP_GUIDE.md](SETUP_GUIDE.md) for full instructions.

---

## ✨ Features

- 🧠 **9-Phase Mixture of Experts Router** — Intelligent query routing across 9 specialist AI models
- 🧬 **Chebyshev DNA Routing Algorithm** — Deterministic, mathematically grounded phase selection
- 📦 **33 Pre-Installed Ollama Models** — Ready to use, no downloads needed
- 🎯 **QLoRA Fine-Tuning Pipeline** — Train domain-specific models on the MatrixFlow codebase using Unsloth
- 🔍 **RAG over MatrixFlow Codebase** — ChromaDB + nomic-embed-text for grounded, citation-backed answers
- 👁️ **Multimodal Vision** — LLaVA 7B + Qwen2.5-VL 7B for image analysis and diagram understanding
- 🎙️ **Speech Interface** — Whisper STT for voice input + Kokoro TTS for voice output
- 🔒 **100% Local, Zero Telemetry** — Verified no outbound connections during inference
- ⚡ **RTX 3060 12GB Optimized** — Tuned for consumer hardware with aggressive VRAM management
- 🏗️ **MatrixFlow DNA Integration** — Routing decisions informed by the parent project's DNA scheduling model

---

## 🖥️ Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | RTX 3060 12GB | RTX 4090 24GB |
| System RAM | 16 GB | 32 GB |
| Storage | 200 GB NVMe SSD | 1 TB NVMe SSD |
| CPU | 8-core x86-64 | 16-core x86-64 |
| OS | Windows 10 | Windows 11 |
| Network | Not required | Not required |

### Software Requirements

| Software | Version | Purpose |
|----------|---------|---------|
| Python | 3.14 | Main runtime |
| Ollama | 0.31.1 | Model serving |
| CUDA Toolkit | 12.x | GPU acceleration |
| Git | 2.40+ | Version control |
| Visual C++ Build Tools | 2022 | Native extensions |

---

## 🗂️ Directory Structure

```
MatrixFlow-SovereignAI/
│
├── README.md                     ← You are here
├── ARCHITECTURE.md               ← Full stack architecture
├── SETUP_GUIDE.md                ← Installation guide
├── MODELS_GUIDE.md               ← All 33 models documented
├── MoE_ROUTER.md                 ← Routing algorithm deep dive
├── FINE_TUNING_GUIDE.md          ← QLoRA fine-tuning walkthrough
├── RAG_GUIDE.md                  ← RAG setup and usage
├── PRIVACY_SECURITY.md           ← Privacy and security guide
├── MULTIMODAL_GUIDE.md           ← Vision, speech, multimodal
├── ROADMAP.md                    ← Development roadmap
│
├── src/                          ← Core source code
│   ├── router/                   ← MoE router implementation
│   │   ├── moe_router.py         ← Main router entry point
│   │   ├── chebyshev.py          ← Chebyshev DNA routing engine
│   │   ├── phase_selector.py     ← Phase assignment logic
│   │   └── feedback.py           ← Router learning/feedback
│   ├── rag/                      ← RAG pipeline
│   │   ├── indexer.py            ← Codebase indexer
│   │   ├── retriever.py          ← Vector similarity search
│   │   └── augmenter.py          ← Prompt augmentation
│   ├── multimodal/               ← Vision and speech
│   │   ├── vision.py             ← LLaVA + Qwen2.5-VL interface
│   │   ├── stt.py                ← Whisper speech-to-text
│   │   └── tts.py                ← Kokoro text-to-speech
│   └── utils/                    ← Shared utilities
│       ├── logger.py             ← Audit logging
│       └── vram_monitor.py       ← GPU memory tracking
│
├── config/                       ← Configuration files
│   ├── router_config.yaml        ← Router phase definitions
│   ├── models.yaml               ← Model registry
│   └── rag_config.yaml           ← RAG pipeline settings
│
├── fine_tuning/                  ← QLoRA fine-tuning pipeline
│   ├── build_dataset.py          ← Extract training data from codebase
│   ├── unsloth_train.py          ← Training script (Unsloth + TRL)
│   ├── export_gguf.py            ← Export to GGUF format
│   └── Modelfile.template        ← Ollama Modelfile template
│
├── scripts/                      ← Utility scripts
│   ├── verify_setup.py           ← Installation verifier
│   ├── index_codebase.py         ← RAG indexing script
│   └── benchmark_router.py       ← Router performance benchmarks
│
├── data/                         ← Local data storage
│   ├── chroma_db/                ← ChromaDB vector store
│   ├── training/                 ← Fine-tuning datasets
│   └── audit_logs/               ← Query audit logs
│
├── tests/                        ← Test suite
│   ├── test_router.py
│   ├── test_rag.py
│   └── test_multimodal.py
│
└── models/                       ← Model metadata and Modelfiles
    ├── matrixflow-expert.Modelfile
    └── model_cards/
```

---

## 🧩 The 9 Expert Phases

| Phase | Role | Model | VRAM |
|-------|------|-------|------|
| Phase 0 | Reasoning | DeepSeek-R1-Distill-Llama-8B-GGUF | ~6 GB |
| Phase 1 | Fast Response | TinyLlama 1.1B | ~0.6 GB |
| Phase 2 | Math / Science | Gemma4 27B Q4 | 9.6 GB |
| Phase 3 | Code Generation | DeepSeek-Coder-V2 16B | ~9 GB |
| Phase 4 | Conversation | Mistral-Nemo 12B | ~7 GB |
| Phase 5 | Creative Writing | Llama 3.1 8B | ~5 GB |
| Phase 6 | Instruction Following | Phi4-Mini 3.8B | ~2.4 GB |
| Phase 7 | Multimodal | Qwen2.5-VL 7B | ~5 GB |
| Phase 8 | Vision Analysis | LLaVA 7B | ~4 GB |

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Full 5-layer stack diagram, routing algorithm, data flow |
| [SETUP_GUIDE.md](SETUP_GUIDE.md) | Step-by-step Windows installation guide |
| [MODELS_GUIDE.md](MODELS_GUIDE.md) | All 33 models: specs, VRAM, performance |
| [MoE_ROUTER.md](MoE_ROUTER.md) | Chebyshev DNA routing deep dive with code examples |
| [FINE_TUNING_GUIDE.md](FINE_TUNING_GUIDE.md) | QLoRA fine-tuning walkthrough for RTX 3060 |
| [RAG_GUIDE.md](RAG_GUIDE.md) | ChromaDB + nomic-embed-text RAG setup |
| [PRIVACY_SECURITY.md](PRIVACY_SECURITY.md) | Threat model, firewall rules, audit logging |
| [MULTIMODAL_GUIDE.md](MULTIMODAL_GUIDE.md) | Vision, speech, and multimodal pipeline |
| [ROADMAP.md](ROADMAP.md) | Development phases from foundation to RISC-V silicon |

---

## 🏗️ Built on MatrixFlow

This project is the AI layer of the **MatrixFlow RISC-V Supercomputer** project (located at `../MatrixFlow-RISCV-Supercomputer`). The parent project's DNA scheduling architecture — which uses polynomial hash functions to deterministically map workloads to compute resources — directly inspired this project's Chebyshev DNA routing system.

The end-state vision: run the entire SovereignAI stack on custom MatrixFlow RISC-V silicon, achieving a fully sovereign AI compute platform from the transistor level up.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

Please read [ARCHITECTURE.md](ARCHITECTURE.md) before contributing to understand the system design.

---

## 📄 License

This project is licensed under the **MIT License**. See `LICENSE` for details.

Model weights are subject to their individual upstream licenses (see [MODELS_GUIDE.md](MODELS_GUIDE.md)).

---

*MatrixFlow SovereignAI — Intelligence that belongs to you.*
