# MatrixFlow SovereignAI — Setup Guide

> Step-by-step installation for Windows (Python 3.14, Ollama 0.31.1, RTX 3060 12GB)

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Step-by-Step Setup](#step-by-step-setup)
3. [Environment Variables](#environment-variables)
4. [Verification](#verification)
5. [Troubleshooting](#troubleshooting)
6. [Windows-Specific Notes](#windows-specific-notes)
7. [requirements.txt Reference](#requirementstxt-reference)

---

## Prerequisites

Before you begin, ensure the following are installed and configured on your Windows machine.

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | RTX 3060 12GB | RTX 4090 24GB |
| RAM | 16 GB | 32 GB |
| Storage | 200 GB NVMe SSD | 1 TB NVMe SSD |
| CPU | 8-core | 16-core |

### Software Prerequisites

| Software | Version | Download |
|----------|---------|----------|
| **Ollama** | 0.31.1 | [ollama.com/download](https://ollama.com/download) |
| **Python** | 3.14 | [python.org/downloads](https://python.org/downloads) |
| **CUDA Toolkit** | 12.x | [developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads) |
| **Git for Windows** | 2.40+ | [git-scm.com](https://git-scm.com) |
| **Visual C++ Build Tools** | 2022 | [visualstudio.microsoft.com/visual-cpp-build-tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) |
| **NVIDIA Driver** | 535+ | Via GeForce Experience or NVIDIA.com |

> **Important**: Install CUDA Toolkit **before** PyTorch. The CUDA version must match your driver. Run `nvidia-smi` to see the maximum supported CUDA version for your driver.

---

## Step-by-Step Setup

### Step 1: Clone the Repository

Open PowerShell and clone the project:

```powershell
git clone https://github.com/yourname/MatrixFlow-SovereignAI.git
cd MatrixFlow-SovereignAI
```

Verify the directory structure is present:

```powershell
ls
# Should show: README.md, src/, config/, fine_tuning/, scripts/, etc.
```

---

### Step 2: Verify Ollama is Running

Ollama must be running as a background service before any models can be used.

```powershell
# Start Ollama server (runs on http://127.0.0.1:11434 by default)
ollama serve

# In a new terminal — verify it's responding
ollama list
```

Expected output of `ollama list` (showing some of your 33 installed models):

```
NAME                             ID              SIZE    MODIFIED
deepseek-r1:8b                   ...             4.9 GB  2 weeks ago
tinyllama:latest                 ...             637 MB  3 weeks ago
gemma4:latest                    ...             9.6 GB  1 week ago
deepseek-coder-v2:16b            ...             8.9 GB  2 weeks ago
mistral-nemo:latest              ...             7.1 GB  2 weeks ago
llama3.1:8b                      ...             4.7 GB  3 weeks ago
phi4-mini:latest                 ...             2.5 GB  1 week ago
qwen2.5-vl:7b                    ...             5.5 GB  5 days ago
llava:7b                         ...             4.1 GB  1 week ago
nomic-embed-text:latest          ...             274 MB  3 weeks ago
...
```

If Ollama is not installed, download the installer from [ollama.com/download](https://ollama.com/download) and run it. Ollama installs as a Windows service and starts automatically on boot.

---

### Step 3: Create Python Virtual Environment

```powershell
# Create the virtual environment
python -m venv .venv

# Activate it (PowerShell)
.\.venv\Scripts\Activate.ps1

# Verify activation — prompt should show (.venv)
python --version
# Python 3.14.x
```

> **PowerShell Execution Policy**: If you get a script execution error, run:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

---

### Step 4: Install Core Dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

This installs the core stack: Ollama Python client, ChromaDB, LangChain chunking utilities, FastAPI, and supporting libraries. See [requirements.txt Reference](#requirementstxt-reference) for the full list.

---

### Step 5: Install PyTorch with CUDA 12.1

PyTorch must be installed with CUDA support for GPU acceleration during fine-tuning and embeddings:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify GPU is available to PyTorch:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
# True
# NVIDIA GeForce RTX 3060
```

---

### Step 6: Install Unsloth for QLoRA Fine-Tuning

```powershell
# Install Unsloth (auto-detects CUDA version)
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# Install TRL for training loop
pip install trl peft accelerate bitsandbytes
```

Verify Unsloth:

```powershell
python -c "import unsloth; print('Unsloth OK')"
```

---

### Step 7: Install ChromaDB for RAG

```powershell
pip install chromadb
```

ChromaDB runs fully locally — no server, no API key, no registration. Verify:

```powershell
python -c "import chromadb; print('ChromaDB version:', chromadb.__version__)"
```

---

### Step 8: Configure Environment Variables

Copy the example environment file and edit it:

```powershell
Copy-Item .env.example .env
notepad .env
```

Edit `.env` with your settings. See the [Environment Variables](#environment-variables) section below for all available options.

---

### Step 9: Pull Required Ollama Models

If any of the 9 primary expert models are not yet installed, pull them now:

```powershell
# Phase 0: Reasoning
ollama pull deepseek-r1:8b

# Phase 1: Fast
ollama pull tinyllama

# Phase 2: Math/Science
ollama pull gemma4

# Phase 3: Code
ollama pull deepseek-coder-v2:16b

# Phase 4: Conversation
ollama pull mistral-nemo

# Phase 5: Creative
ollama pull llama3.1:8b

# Phase 6: Instructions
ollama pull phi4-mini

# Phase 7: Multimodal
ollama pull qwen2.5-vl:7b

# Phase 8: Vision
ollama pull llava:7b

# Embedding model (for RAG)
ollama pull nomic-embed-text
```

> **Storage Note**: The 9 primary models require approximately 55 GB of disk space total. Ensure your NVMe has sufficient free space.

---

### Step 10: Run the Verification Script

```powershell
python scripts/verify_setup.py
```

---

## Environment Variables

Configure these in your `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama API endpoint (localhost only for security) |
| `OLLAMA_NOPRUNE` | `1` | Prevent Ollama from auto-pruning unused models |
| `CHROMA_DB_PATH` | `./data/chroma_db` | ChromaDB persistent storage directory |
| `MODEL_CACHE_DIR` | `./models` | Local model metadata cache |
| `LOG_LEVEL` | `INFO` | Logging verbosity: DEBUG, INFO, WARNING, ERROR |
| `AUDIT_LOG_PATH` | `./data/audit_logs` | Directory for query audit logs |
| `RAG_ENABLED` | `true` | Enable/disable RAG augmentation globally |
| `RAG_TOP_K` | `5` | Number of chunks to retrieve per query |
| `CONFIDENCE_THRESHOLD` | `0.6` | Minimum Chebyshev score before fallback |
| `ENABLE_TTS` | `false` | Enable Kokoro text-to-speech output |
| `ENABLE_STT` | `false` | Enable Whisper speech-to-text input |
| `CODEBASE_PATH` | `../MatrixFlow-RISCV-Supercomputer` | Path to MatrixFlow codebase for RAG indexing |
| `MATRIXFLOW_EXPERT_MODEL` | `` | Path to fine-tuned MatrixFlow expert GGUF |
| `VRAM_BUDGET_GB` | `11.0` | Maximum VRAM to allocate (leave 1GB headroom) |

---

## Verification

The verification script checks all components and prints a colour-coded status report:

```
MatrixFlow SovereignAI — Setup Verification
============================================

[✅] Python 3.14.0        — OK
[✅] CUDA 12.1            — OK  (RTX 3060, 12 GB)
[✅] PyTorch 2.3.0+cu121  — OK  (GPU available)
[✅] Ollama 0.31.1        — OK  (listening on 127.0.0.1:11434)
[✅] Unsloth              — OK  (QLoRA ready)
[✅] ChromaDB 0.5.x       — OK  (persistent store)
[✅] nomic-embed-text     — OK  (768-dim embeddings)

Expert Models:
  [✅] Phase 0: deepseek-r1:8b          (4.9 GB)
  [✅] Phase 1: tinyllama:latest         (637 MB)
  [✅] Phase 2: gemma4:latest            (9.6 GB)
  [✅] Phase 3: deepseek-coder-v2:16b   (8.9 GB)
  [✅] Phase 4: mistral-nemo:latest      (7.1 GB)
  [✅] Phase 5: llama3.1:8b             (4.7 GB)
  [✅] Phase 6: phi4-mini:latest         (2.5 GB)
  [✅] Phase 7: qwen2.5-vl:7b           (5.5 GB)
  [✅] Phase 8: llava:7b                (4.1 GB)

Total models installed: 33
Total model storage:    ~180 GB

============================================
🎉 All checks passed! SovereignAI is ready.
Run: python src/router/moe_router.py --interactive
```

---

## Troubleshooting

### 1. Ollama Not Responding

**Symptom**: `ConnectionRefusedError` when calling Ollama API.

**Fix**:
```powershell
# Check if Ollama process is running
Get-Process ollama -ErrorAction SilentlyContinue

# Start it manually
ollama serve

# Verify it's listening
netstat -an | findstr 11434
# Should show: TCP  127.0.0.1:11434  LISTENING
```

---

### 2. CUDA Out of Memory (OOM)

**Symptom**: `RuntimeError: CUDA out of memory` during fine-tuning or when loading large models.

**Fix**:
```powershell
# Check current VRAM usage
nvidia-smi

# Unload all Ollama models (frees VRAM)
ollama stop --all

# Reduce batch size in fine_tuning/unsloth_train.py:
# per_device_train_batch_size = 1  (down from 2)
# gradient_accumulation_steps = 8  (up from 4)
```

---

### 3. Model Not Found

**Symptom**: `Error: model 'deepseek-r1:8b' not found`.

**Fix**:
```powershell
# Check what's installed
ollama list

# Pull the missing model
ollama pull deepseek-r1:8b
```

---

### 4. ChromaDB Import Error

**Symptom**: `ModuleNotFoundError: No module named 'chromadb'`.

**Fix**:
```powershell
# Ensure your venv is active
.\.venv\Scripts\Activate.ps1

# Reinstall ChromaDB
pip install --force-reinstall chromadb
```

---

### 5. Port 11434 Already in Use

**Symptom**: `[Errno 10048] Address already in use`.

**Fix**:
```powershell
# Find what's using the port
netstat -ano | findstr 11434

# Kill the process (replace PID with actual PID)
Stop-Process -Id <PID> -Force

# Or change Ollama port
$env:OLLAMA_HOST = "http://127.0.0.1:11435"
ollama serve
```

---

### 6. Python Version Mismatch

**Symptom**: Syntax errors or `ImportError` with Python 3.10/3.11.

**Fix**:
```powershell
# Check Python version
python --version

# If wrong version, specify explicitly
py -3.14 -m venv .venv
```

---

### 7. Slow Inference

**Symptom**: Response takes >30 seconds for small queries.

**Diagnosis**:
```powershell
# Check if GPU is being used
nvidia-smi dmon -s u -d 1
# GPU utilization should be >50% during inference
```

**Fix**: Ensure Ollama is using GPU layers. Check Ollama logs in `%APPDATA%\Ollama\logs\`.

---

### 8. Virtual Environment Issues

**Symptom**: Packages not found even after `pip install`.

**Fix**:
```powershell
# Delete and recreate venv
Remove-Item -Recurse -Force .venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Windows-Specific Notes

- **WSL2 (Optional)**: Ollama runs natively on Windows. WSL2 is not required but can be used if you prefer a Linux development environment. Note: GPU passthrough to WSL2 requires NVIDIA's WSL2 driver package.
- **PowerShell Execution Policy**: You may need to set `RemoteSigned` policy to run activation scripts (see Step 3).
- **PATH Setup**: Ensure `C:\Python314` and `C:\Python314\Scripts` are in your system PATH. Python's installer offers to do this automatically — always select this option.
- **Long Path Support**: Enable long path support to avoid issues with deep directory structures: `New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force`
- **Antivirus**: Some antivirus software may flag GGUF model files. Exclude your Ollama models directory (`%USERPROFILE%\.ollama\models`) from real-time scanning to avoid I/O bottlenecks.

---

## requirements.txt Reference

```
# Core AI
ollama>=0.1.8
openai>=1.0.0  # for compatible APIs

# Fine-tuning
torch>=2.3.0
trl>=0.8.0
peft>=0.10.0
accelerate>=0.29.0
bitsandbytes>=0.43.0
datasets>=2.18.0
transformers>=4.40.0

# RAG
chromadb>=0.5.0
langchain>=0.1.0
langchain-community>=0.0.20

# Multimodal
openai-whisper>=20231117
pillow>=10.0.0

# API / Web
fastapi>=0.110.0
uvicorn>=0.29.0
pydantic>=2.6.0

# Utilities
python-dotenv>=1.0.0
rich>=13.7.0
tiktoken>=0.6.0
numpy>=1.26.0
scipy>=1.13.0
tqdm>=4.66.0
pyyaml>=6.0.1

# Testing
pytest>=8.1.0
pytest-asyncio>=0.23.0
```
