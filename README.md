# HIT400 Capstone Project: Shona Speech-to-Speech System

Welcome to the unified source repository for the Shona Speech-to-Speech (S2S) translation and orchestration system. This repository consolidated the entire engineering pipeline, from raw dataset curation and cleaning to fine-tuning state-of-the-art acoustic and text-to-speech models, concluding with a real-time web application showcase.

---

## 🛠️ System Architecture

The capstone project is composed of four logical pipelines, organized modularly:

```mermaid
graph TD
    A[Raw Shona Audio & Text] --> B[data-pipeline]
    B -->|Normalized Datasets| C[wav2vec2-bert-asr]
    B -->|Cleaned Transcripts & Audio| D[f5-tts]
    C -->|Shona Speech Recognition API| E[s2s-application]
    D -->|Shona Speech Synthesis API| E
    E -->|Real-time Orchestration| F[Client-Server Web App Interface]
```

1. **`data-pipeline/`**: The data curation, speaker classification, volume normalization, and audio-text alignment module.
2. **`wav2vec2-bert-asr/`**: Acoustic training scripts for fine-tuning the Wav2Vec2-BERT and Whisper models on Shona voice datasets.
3. **`f5-tts/`**: Text-to-Speech fine-tuning configurations, Shona tokenizer design, benchmark, and inference implementations for F5-TTS.
4. **`s2s-application/`**: Real-time end-to-end orchestration client (React/Vite) and backend server (Bun) facilitating ultra-low latency voice translation using LiveKit.

---

## 📂 Repository Structure

Below is the directory structure of this consolidated source submission:

```text
h400-shona-speech/
├── README.md                 # Master system documentation (this file)
├── data-pipeline/            # Data cleaning, speaker verification & curation
│   ├── pyproject.toml        # Dependency definitions (uv format)
│   ├── uv.lock               # Lockfile for dependency integrity
│   ├── README.md             # Data-pipeline documentation
│   └── src/                  # Audio engineering and ingestion source files
├── wav2vec2-bert-asr/        # ASR acoustic training & inference
│   ├── pyproject.toml        # Python configurations
│   ├── uv.lock               # ASR environment lockfile
│   ├── README.md             # ASR pipeline setup and usage
│   └── *.py                  # Fine-tuning, HF uploading, and evaluation scripts
├── f5-tts/                   # TTS acoustic training, tokenization & synthesis
│   ├── pyproject.toml        # Python configurations
│   ├── uv.lock               # TTS environment lockfile
│   ├── README.md             # TTS pipeline setup and usage
│   ├── configs/              # F5 training configs
│   ├── eval/                 # TTS quality evaluation scripts
│   ├── scripts/              # Helper utility scripts
│   └── sna_f5_tts/           # Core synthesis package
└── s2s-application/          # Real-time Speech-to-Speech Web Orchestrator
    ├── README.md             # Client-Server setup guidelines
    ├── package.json          # Node package requirements
    ├── bun.lock              # Bun environment lockfile
    ├── s2s.client/           # Live React-based frontend web interface
    └── s2s.server/           # LiveKit orchestration server backend
```

---

## 🚀 Getting Started

To run or review any of the modules, copy their corresponding environment template file and supply your configurations:

```bash
# Example: Setting up environment configuration
cp data-pipeline/.env.example data-pipeline/.env
cp wav2vec2-bert-asr/.env.example wav2vec2-bert-asr/.env
cp f5-tts/.env.example f5-tts/.env
cp s2s-application/s2s.server/.env.example s2s-application/s2s.server/.env
```

### Module Prerequisites

#### 🐍 Python Modules (`data-pipeline`, `wav2vec2-bert-asr`, `f5-tts`)
We recommend using **`uv`** for lightning-fast and isolated virtual environments.
```bash
# Create and sync python environments using uv inside any python module
uv venv
uv pip install -e .
```

#### ⚡ Web Module (`s2s-application`)
The client-server web system is orchestrated using **`Bun`** or **`Node.js`**.
```bash
cd s2s-application
bun install
# To launch the local server
cd s2s.server && bun run src/index.ts
# To launch the frontend
cd ../s2s.client && bun run dev
```

---

## 🎓 Candidate Information
* **Name:** [Your Name Here]
* **Registration Number:** [Your Registration Number Here]
* **Department:** Computer Science / Software Engineering
* **Project Title:** Shona Speech-to-Speech Translation & Orchestration System
* **Submission Date:** May 2026
