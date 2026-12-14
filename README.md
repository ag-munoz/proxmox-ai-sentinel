# 🛡️ proxmox-ai-sentinel

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=flat&logo=python&logoColor=white)]()
[![Proxmox](https://img.shields.io/badge/Proxmox_VE-E57000?style=flat&logo=proxmox&logoColor=white)]()
[![llama.cpp](https://img.shields.io/badge/llama.cpp-GGUF_AVX2-181717?style=flat&logo=cplusplus&logoColor=white)]()
[![SQLite](https://img.shields.io/badge/SQLite-vec_+_FTS5-003B57?style=flat&logo=sqlite&logoColor=white)]()
[![ONNX](https://img.shields.io/badge/ONNX_Runtime-FastEmbed-005CED?style=flat&logo=onnx&logoColor=white)]()
[![Web API](https://img.shields.io/badge/HTTP_%26_SSE_API-AsyncIO-10B981?style=flat&logo=fastapi&logoColor=white)]()
[![Telegram](https://img.shields.io/badge/Telegram_Bot-26A5E4?style=flat&logo=telegram&logoColor=white)]()
[![Tests](https://img.shields.io/badge/Tests-28_Passed-2EA44F?style=flat&logo=pytest&logoColor=white)]()
[![Status](https://img.shields.io/badge/Status-Active-success.svg)]()

A **100% self-hosted** Python AIOps agent to monitor, query in natural language (with real-time SSE streaming), correlate, and diagnose LXC containers on **Proxmox VE**—purpose-built to run inside a resource-constrained homelab (8 GB of RAM shared across the entire node) without keeping AI models resident in memory.

> **Design philosophy:** *Deterministic collection, filtering, and direct status queries first; ephemeral local inference only when needed.*

---

## 📐 Architecture

The agent decouples **deterministic monitoring and querying** (REST telemetry + RRD metrics + structural log filtering) from **generative inference** (`llama.cpp` spawned on demand as a subprocess using GBNF grammars or token-by-token streaming):

```text
                    ┌──────────────────────────────────────────────┐
                    │  Web Chat (/api/chat, /stream) · (--ask)     │
                    │  Telegram (free-form chat / commands)        │
                    │  systemd timer (--check, 10m)                │
                    └──────────────────────┬───────────────────────┘
                                           │
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │  1. Proxmox VE Collector (async httpx)  │
                      │  /status/current + /rrddata (1h)        │
                      └────────────────────┬────────────────────┘
                                           │
                 Direct status query or all healthy (<85%)?
                 ├── YES ──► Deterministic response in <1s (0 MB AI)
                 │
                 └── NO (anomaly or analytical / IaC / log query)
                                           │
               ┌───────────────────────────┴───────────────────────────┐
               ▼                                                       ▼
┌──────────────────────────────┐                       ┌───────────────────────────────┐
│ 2. SSH Log Collector         │                       │ 3. Hybrid IaC RAG (SQLite)    │
│ journalctl -p err..emerg     │                       │ sqlite-vec + FTS5 + RRF       │
│ Deduplication (<380 tokens)  │                       │ (Homelab .tf & .yml/.yaml)    │
└──────────────┬───────────────┘                       └───────────────┬───────────────┘
               │                                                       │
               │                                       [Unloads ONNX model from RAM]
               └───────────────────────────┬───────────────────────────┘
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │ 4. PromptBuilder (ChatML / Gemma-2)     │
                      │ Strict budget <= 1500 tokens            │
                      └────────────────────┬────────────────────┘
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │ 5. LlamaRunner (ephemeral llama-cli)    │
                      │ 2B-3B Q4_K_M model (GBNF or SSE)        │
                      │ (Frees 100% of RAM upon completion)     │
                      └────────────────────┬────────────────────┘
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │ 6. Web / CLI / Telegram Response        │
                      │    (+ SQLite cooldown on alerts)        │
                      └─────────────────────────────────────────┘
```

### ⚙️ Hardware & Design Constraints

- **Target node:** HP ProDesk G4 SFF (8th-gen Intel CPU with AVX2, 8 GB RAM shared across all services).
- **Dedicated container (`ia-lxc`):** 2.5–3 GB RAM + 1 GB swap. At idle, the Python process consumes ~40 MB; when diagnosing issues or answering analytical queries, it loads the ONNX embedding model, unloads it from RAM before invoking `llama-cli`, and releases all memory back to the OS as soon as inference completes (or immediately if the client closes the SSE connection mid-response).
- **Principle of least privilege:** Proxmox API token with the read-only `PVEAuditor` role and SSH `journalctl` extraction with no write permissions.
- **Zero heavy dependencies:** No PyTorch, no LangChain, no FastAPI, and no persistent background LLM servers.

---

## 🗺️ Supported Homelab Topology

The deterministic router (`Settings.resolve_vmid`) maps service names or CTIDs to their corresponding container before querying Proxmox or the IaC index:

| CTID | Hostname | Primary Services |
| :--- | :--- | :--- |
| `100` | `media-lxc` | Jellyfin, Sonarr, torrent client |
| `101` | `proxy-lxc` | Reverse proxy |
| `102` | `runner-lxc` | CI/CD runners |
| `103` | `flowy-lxc` | Workflow automation |
| `104` | `ia-lxc` | `proxmox-ai-sentinel` + `llama-cli` |

*(Declarative Terraform and Ansible infrastructure definitions live in the separate repository `ag-munoz/homelab`, which the RAG module indexes locally in read-only mode.)*

---

## 📁 Project Structure

```text
proxmox-ai-sentinel/
├── pyproject.toml                  # Dependencies and sentinel package configuration
├── scripts/
│   ├── benchmark.py                # Per-phase latency and peak RSS benchmarking (llama-cli)
│   └── chat_cli.py                 # Interactive CLI chat session (live .env mode and --mock)
├── src/sentinel/
│   ├── config.py                   # Typed configuration with pydantic-settings and SecretStr
│   ├── main.py                     # SentinelMonitor orchestrator, ask()/ask_stream(), cooldown & CLI
│   ├── web.py                      # Async HTTP/SSE server (/api/chat, /stream, /status & embedded UI)
│   ├── telegram.py                 # Async Telegram bot (whitelist, free-form chat & commands)
│   ├── collectors/
│   │   ├── proxmox.py              # Proxmox REST client (/status/current + /rrddata)
│   │   └── logs.py                 # SSH log collector and deterministic compressor (<380 tokens)
│   ├── rag/
│   │   ├── indexer.py              # HCL/YAML chunking, incremental SHA-256 hashing & FastEmbed ONNX
│   │   └── retriever.py            # Hybrid sqlite-vec + FTS5 search with RRF
│   └── llm/
│       ├── schemas.py              # DiagnosisReport / ChatResponse schemas and GBNF grammars
│       ├── prompt.py               # Token-budgeted PromptBuilder (diagnostics, chat & SSE)
│       └── runner.py               # Ephemeral llama-cli runner (GBNF and UTF-8 streaming)
└── tests/
    ├── test_proxmox.py             # Tests for Proxmox API, RRD metrics & alert thresholds
    ├── test_logs.py                # Tests for log filtering, deduplication & token ceiling
    ├── test_rag.py                 # Tests for IaC chunking, incremental indexing & RRF
    ├── test_llm.py                 # Tests for GBNF, JSON parsing, PromptBuilder & LlamaRunner
    ├── test_phase4.py              # Tests for --check fast-path, cooldown, ONNX unload & bot
    └── test_chat_web.py            # Tests for ask(), HTTP /api/chat, Bearer auth & HTML UI
```

---

## 🛠️ Tech Stack

- **Core & validation:** Python 3.12+, `pydantic` v2, `pydantic-settings`, `httpx` (async HTTP/2).
- **Local hybrid RAG:** `sqlite-vec` (vector search) + SQLite `FTS5` (BM25 lexical search) merged via *Reciprocal Rank Fusion* (RRF) + `fastembed` (`BAAI/bge-small-en-v1.5` on ONNX Runtime).
- **Local inference:** `llama.cpp` (`llama-cli` compiled with `-DGGML_AVX2=ON`) running `Q4_K_M` quantized models (`Qwen2.5-Coder-3B-Instruct` or `Gemma-2-2B-it`) with constrained decoding via **GBNF** grammars (`DiagnosisReport` and `ChatResponse`) or incremental UTF-8 decoding for streaming.
- **Interfaces & automation:** Zero-dependency `asyncio` HTTP/SSE server (`POST /api/chat`, `POST /api/chat/stream`, CORS, optional Bearer token, and self-contained web UI), Telegram Bot API (`httpx` long-polling), and `systemd` (`timer` + `service`).

---

## 🚀 Installation & LXC Deployment

### 1. Prerequisites on `ia-lxc`

```bash
sudo apt update && sudo apt install -y \
  git cmake build-essential python3 python3-venv python3-pip openssh-client curl
```

### 2. Compile `llama-cli` with AVX2 and download a GGUF model

```bash
git clone --depth 1 [https://github.com/ggml-org/llama.cpp.git](https://github.com/ggml-org/llama.cpp.git) ~/llama.cpp
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_AVX2=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON
cmake --build ~/llama.cpp/build --target llama-cli -j 4

mkdir -p ~/models
curl -L -o ~/models/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  "[https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf)"
```

### 3. Install `proxmox-ai-sentinel`

```bash
git clone https://github.com/ag-munoz/proxmox-ai-sentinel.git ~/proxmox-ai-sentinel

cd ~/proxmox-ai-sentinel
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[dev]"
```

### 4. Configure `.env`

Create a `.env` file in the project root (`chmod 600 .env`):

```dotenv
# Proxmox VE (read-only PVEAuditor token)
PVE_URL=https://192.168.1.10:8006
PVE_TOKEN_ID=sentinel@pve!monitor
PVE_SECRET=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
PVE_NODE=pve
PVE_VERIFY_SSL=false

# Deterministic detection thresholds
CPU_ALERT_THRESHOLD=85.0
MEM_ALERT_THRESHOLD=85.0

# Web Server / Chat & SSE Streaming API (--web)
WEB_HOST=0.0.0.0
WEB_PORT=8080
WEB_CORS_ORIGINS=*
# WEB_API_TOKEN=change-this-secret-token

# SSH log collection (jump via Proxmox host using pct exec)
SSH_USER=sentinel
SSH_KEY_PATH=/home/sentinel/.ssh/id_ed25519
SSH_VIA_PROXMOX_HOST=true
PROXMOX_SSH_HOST=192.168.1.10

# Local RAG (Terraform / Ansible)
RAG_DB_PATH=/home/sentinel/proxmox-ai-sentinel/data/rag.sqlite3
INFRA_REPO_PATH=/home/sentinel/homelab

# Ephemeral llama.cpp inference
LLM_MODEL_PATH=/home/sentinel/models/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf
LLAMA_BINARY_PATH=/home/sentinel/llama.cpp/build/bin/llama-cli
LLM_PROMPT_FORMAT=chatml
LLM_CONTEXT_SIZE=2048
LLM_MAX_TOKENS=384
LLM_THREADS=4
LLM_TIMEOUT=45.0

# Telegram bot and proactive alerts (optional)
TELEGRAM_BOT_TOKEN=123456789:ABCdefGHIjklMNOpqrsTUVwxyz
TELEGRAM_ALLOWED_CHAT_IDS=[123456789]
ALERT_COOLDOWN_SECONDS=3600
STATE_DB_PATH=/home/sentinel/proxmox-ai-sentinel/data/sentinel_state.sqlite3
```

---

## 🤖 Usage

### 💻 CLI Commands & Console Chat

```bash
# Incrementally index .tf and .yml/.yaml files from the homelab repository
.venv/bin/python -m sentinel.main --index

# Run a deterministic monitoring pass (exits in <1s if all containers are healthy)
.venv/bin/python -m sentinel.main --check

# Ask a natural-language question from the terminal (structured JSON output)
.venv/bin/python -m sentinel.main --ask "How is jellyfin doing?"
.venv/bin/python -m sentinel.main --ask "Which container is consuming the most RAM right now?"

# Start a continuous interactive CLI chat session (or --mock without a model/Proxmox)
.venv/bin/python scripts/chat_cli.py
.venv/bin/python scripts/chat_cli.py --mock

# Run an on-demand diagnostic against a service name or CTID (JSON DiagnosisReport output)
.venv/bin/python -m sentinel.main --diagnose jellyfin
.venv/bin/python -m sentinel.main --diagnose 100

# Launch the HTTP/SSE query server (/api/chat, /api/chat/stream & web UI)
.venv/bin/python -m sentinel.main --web

# Start the interactive Telegram bot
.venv/bin/python -m sentinel.main --bot
```

### 🌐 HTTP API, SSE Streaming & Web UI (`--web`)

Running `python -m sentinel.main --web` starts a lightweight server at `http://<IA_LXC_IP>:8080` with CORS support (`WEB_CORS_ORIGINS`) and optional authentication via `Authorization: Bearer <WEB_API_TOKEN>`:

- **`GET /`**: Self-contained web UI wired to SSE streaming for querying the homelab directly from a browser.
- **`GET /api/status`**: Returns real-time JSON telemetry for all LXC containers.
- **`POST /api/chat`**: Returns a complete answer in a single JSON payload (`ChatAnswer`).
- **`POST /api/chat/stream`**: Streams **Server-Sent Events (`text/event-stream`)** emitting JSON events (`meta`, `token`, `done`, `error`) token by token in real time. Sets `X-Accel-Buffering: no` for reverse proxies (Nginx/Caddy) and immediately terminates the `llama-cli` subprocess if the client disconnects:

```bash
# Standard JSON query
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How much RAM is allocated to media-lxc in Terraform?"}'

# Token-by-token SSE streaming query
curl -N -X POST http://localhost:8080/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Which container is consuming the most RAM right now?"}'
```

### 💬 Telegram Chat & Commands

- **Free-form queries (no `/` prefix):** Any direct message (*"How is proxy-lxc doing?"*, *"Why is sonarr failing?"*) is automatically routed to `SentinelMonitor.ask()`.
- `/estado`: Queries the Proxmox API in parallel and displays CPU, RAM, swap, disk usage, and active alerts for every LXC container in under 1 second (without waking the LLM).
- `/diagnostico <service|vmid>`: Gathers telemetry, recent deduplicated `journalctl` errors, and relevant Terraform/Ansible snippets, invokes `llama-cli`, and returns the root cause, supporting evidence, and recommended actions. If no target is specified, it automatically inspects the first container exhibiting anomalies.
- `/indexar`: Triggers an incremental SHA-256 re-index of the IaC repository.

### 📊 Latency & Memory Benchmark

```bash
# Dry-run simulation without a GGUF model (useful during development)
python scripts/benchmark.py --mock

# Live benchmark on ia-lxc (measures cold latency and peak RSS of llama-cli)
.venv/bin/python scripts/benchmark.py \
  --model /home/sentinel/models/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  --binary /home/sentinel/llama.cpp/build/bin/llama-cli \
  --format chatml \
  --threads 4
```

---

## 🧪 Tests

The test suite comprises **28 unit and async tests** (requiring no live Proxmox connection, SSH access, or GGUF model):

```bash
python -m pytest -v
```
