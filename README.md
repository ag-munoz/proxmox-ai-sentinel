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

Agente AIOps **100 % self-hosted** en Python para monitorizar, consultar en lenguaje natural (con respuestas en tiempo real vía SSE), correlacionar y diagnosticar contenedores LXC en **Proxmox VE**, diseñado específicamente para ejecutarse dentro de un homelab con recursos limitados (8 GB de RAM compartidos en todo el nodo) sin mantener modelos de IA residentes en memoria.

> **Filosofía de diseño:** *Recolección, filtrado y consultas directas deterministas primero; inferencia local efímera solo cuando hace falta.*

---

## 📐 Arquitectura

El agente separa la **vigilancia y consulta determinista** (telemetría REST + métricas RRD + filtrado estructural de logs) de la **inferencia generativa** (`llama.cpp` lanzado como subproceso bajo demanda con gramáticas GBNF o streaming token a token):

```text
                    ┌──────────────────────────────────────────┐
                    │  Web Chat (/api/chat, /stream) · (--ask) │
                    │  Telegram (chat libre / comandos)        │
                    │  systemd timer (--check, 10m)            │
                    └────────────────────┬─────────────────────┘
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │  1. Colector Proxmox VE (async httpx) │
                     │  /status/current + /rrddata (1h)      │
                     └───────────────────┬───────────────────┘
                                         │
                 ¿Consulta directa de estado o todo sano (<85%)?
                 ├── SÍ ──► Respuesta determinista en <1 s (0 MB IA)
                 │
                 └── NO (anomalía o pregunta analítica / IaC / logs)
                                         │
               ┌─────────────────────────┴─────────────────────────┐
               ▼                                                   ▼
┌──────────────────────────────┐                   ┌───────────────────────────────┐
│ 2. Colector Logs SSH         │                   │ 3. RAG Híbrido IaC (SQLite)   │
│ journalctl -p err..emerg     │                   │ sqlite-vec + FTS5 + RRF       │
│ Deduplicación (<380 tokens)  │                   │ (.tf y .yml/.yaml del homelab)│
└──────────────┬───────────────┘                   └───────────────┬───────────────┘
               │                                                   │
               │                                   [Libera modelo ONNX de RAM]
               └─────────────────────────┬─────────────────────────┘
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ 4. PromptBuilder (ChatML / Gemma-2)   │
                     │ Presupuesto estricto <= 1500 tokens   │
                     └───────────────────┬───────────────────┘
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ 5. LlamaRunner (llama-cli efímero)    │
                     │ Modelo 2B-3B Q4_K_M (GBNF o SSE)      │
                     │ (Libera 100 % de RAM al terminar)     │
                     └───────────────────┬───────────────────┘
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ 6. Respuesta Web / CLI / Telegram     │
                     │    (+ Cooldown SQLite en alertas)     │
                     └───────────────────────────────────────┘
```

### ⚙️ Restricciones de hardware y diseño

- **Nodo objetivo:** HP ProDesk G4 SFF (CPU Intel 8.ª gen con AVX2, 8 GB de RAM compartidos entre todos los servicios).
- **Contenedor dedicado (`ia-lxc`):** 2.5–3 GB de RAM + 1 GB de swap. En reposo el proceso Python consume ~40 MB; al diagnosticar o responder consultas analíticas carga el modelo ONNX de embeddings, lo descarga de RAM antes de invocar `llama-cli` y devuelve toda la memoria al sistema operativo en cuanto termina la inferencia (o si el cliente cierra la conexión SSE a mitad de respuesta).
- **Principio de mínimo privilegio:** Token API de Proxmox con rol `PVEAuditor` (solo lectura) y extracción de `journalctl` por SSH sin permisos de escritura.
- **Sin dependencias pesadas:** Sin PyTorch, sin LangChain, sin FastAPI y sin servidores LLM permanentes en segundo plano.

---

## 🗺️ Topología del homelab soportada

El enrutador determinista (`Settings.resolve_vmid`) traduce nombres de servicios o CTIDs a su contenedor correspondiente antes de consultar Proxmox o el índice IaC:

| CTID | Hostname | Servicios principales |
| :--- | :--- | :--- |
| `100` | `media-lxc` | Jellyfin, Sonarr, cliente torrent |
| `101` | `proxy-lxc` | Reverse proxy |
| `102` | `runner-lxc` | Runners CI/CD |
| `103` | `flowy-lxc` | Automatización de flujos |
| `104` | `ia-lxc` | `proxmox-ai-sentinel` + `llama-cli` |

*(La definición declarativa de la infraestructura en Terraform y Ansible vive en el repositorio separado `ag-munoz/homelab`, que el módulo RAG indexa localmente en modo solo lectura).*

---

## 📁 Estructura del proyecto

```text
proxmox-ai-sentinel/
├── pyproject.toml                  # Dependencias y configuración del paquete sentinel
├── scripts/
│   ├── benchmark.py                # Medición de latencia por fase y pico de RSS (llama-cli)
│   └── chat_cli.py                 # Chat interactivo en consola (modo real .env y --mock)
├── src/sentinel/
│   ├── config.py                   # Configuración tipada con pydantic-settings y SecretStr
│   ├── main.py                     # Orquestador SentinelMonitor, ask()/ask_stream(), cooldown y CLI
│   ├── web.py                      # Servidor HTTP/SSE asíncrono (/api/chat, /stream, /status y UI)
│   ├── telegram.py                 # Bot asíncrono Telegram (whitelist, chat libre y comandos)
│   ├── collectors/
│   │   ├── proxmox.py              # Cliente REST Proxmox (/status/current + /rrddata)
│   │   └── logs.py                 # Colector SSH y compresor determinista (<380 tokens)
│   ├── rag/
│   │   ├── indexer.py              # Chunking HCL/YAML, SHA-256 incremental y FastEmbed ONNX
│   │   └── retriever.py            # Búsqueda híbrida sqlite-vec + FTS5 con RRF
│   └── llm/
│       ├── schemas.py              # Esquemas DiagnosisReport / ChatResponse y gramáticas GBNF
│       ├── prompt.py               # PromptBuilder acotado en tokens (diagnóstico, chat y SSE)
│       └── runner.py               # Ejecutor efímero de llama-cli (GBNF y streaming UTF-8)
└── tests/
    ├── test_proxmox.py             # Tests de API Proxmox, métricas RRD y umbrales
    ├── test_logs.py                # Tests de filtrado, deduplicación y techo de tokens
    ├── test_rag.py                 # Tests de chunking IaC, indexación incremental y RRF
    ├── test_llm.py                 # Tests de GBNF, parsing JSON, PromptBuilder y LlamaRunner
    ├── test_phase4.py              # Tests de fast-path --check, cooldown, ONNX unload y bot
    └── test_chat_web.py            # Tests de ask(), API HTTP /api/chat, auth Bearer y UI HTML
```

---

## 🛠️ Stack técnico

- **Core y validación:** Python 3.12+, `pydantic` v2, `pydantic-settings`, `httpx` (HTTP/2 asíncrono).
- **RAG híbrido local:** `sqlite-vec` (búsqueda vectorial) + SQLite `FTS5` (búsqueda léxica BM25) fusionados con *Reciprocal Rank Fusion* (RRF) + `fastembed` (`BAAI/bge-small-en-v1.5` sobre ONNX Runtime).
- **Inferencia local:** `llama.cpp` (`llama-cli` compilado con `-DGGML_AVX2=ON`) ejecutando modelos cuantizados `Q4_K_M` (`Qwen2.5-Coder-3B-Instruct` o `Gemma-2-2B-it`) con salida restringida mediante gramáticas **GBNF** (`DiagnosisReport` y `ChatResponse`) o decodificación UTF-8 incremental para streaming.
- **Interfaces y automatización:** Servidor HTTP/SSE `asyncio` sin dependencias extra (`POST /api/chat`, `POST /api/chat/stream`, CORS, Bearer token opcional y UI web embebida), Telegram Bot API (`httpx` long-polling) y `systemd` (`timer` + `service`).

---

## 🚀 Instalación y despliegue en LXC

### 1. Requisitos previos en `ia-lxc`

```bash
sudo apt update && sudo apt install -y \
  git cmake build-essential python3 python3-venv python3-pip openssh-client curl
```

### 2. Compilar `llama-cli` con AVX2 y descargar un modelo GGUF

```bash
git clone --depth 1 [https://github.com/ggml-org/llama.cpp.git](https://github.com/ggml-org/llama.cpp.git) ~/llama.cpp
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_AVX2=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON
cmake --build ~/llama.cpp/build --target llama-cli -j 4

mkdir -p ~/models
curl -L -o ~/models/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  "[https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf)"
```

### 3. Instalar `proxmox-ai-sentinel`

```bash
git clone [https://github.com/ag-munoz/proxmox-ai-sentinel.git](https://github.com/ag-munoz/proxmox-ai-sentinel.git) ~/proxmox-ai-sentinel
git clone [https://github.com/ag-munoz/homelab.git](https://github.com/ag-munoz/homelab.git) ~/homelab

cd ~/proxmox-ai-sentinel
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[dev]"
```

### 4. Configurar `.env`

Crea el fichero `.env` en la raíz del proyecto (`chmod 600 .env`):

```dotenv
# Proxmox VE (token de solo lectura PVEAuditor)
PVE_URL=[https://192.168.1.10:8006](https://192.168.1.10:8006)
PVE_TOKEN_ID=sentinel@pve!monitor
PVE_SECRET=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
PVE_NODE=pve
PVE_VERIFY_SSL=false

# Umbrales de detección determinista
CPU_ALERT_THRESHOLD=85.0
MEM_ALERT_THRESHOLD=85.0

# Servidor Web / API de Chat y Streaming SSE (--web)
WEB_HOST=0.0.0.0
WEB_PORT=8080
WEB_CORS_ORIGINS=*
# WEB_API_TOKEN=cambia-este-token-secreto

# Recolección de logs vía SSH (salto por host Proxmox con pct exec)
SSH_USER=sentinel
SSH_KEY_PATH=/home/sentinel/.ssh/id_ed25519
SSH_VIA_PROXMOX_HOST=true
PROXMOX_SSH_HOST=192.168.1.10

# RAG local (Terraform / Ansible)
RAG_DB_PATH=/home/sentinel/proxmox-ai-sentinel/data/rag.sqlite3
INFRA_REPO_PATH=/home/sentinel/homelab

# Inferencia efímera llama.cpp
LLM_MODEL_PATH=/home/sentinel/models/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf
LLAMA_BINARY_PATH=/home/sentinel/llama.cpp/build/bin/llama-cli
LLM_PROMPT_FORMAT=chatml
LLM_CONTEXT_SIZE=2048
LLM_MAX_TOKENS=384
LLM_THREADS=4
LLM_TIMEOUT=45.0

# Bot de Telegram y alertas proactivas (opcional)
TELEGRAM_BOT_TOKEN=123456789:ABCdefGHIjklMNOpqrsTUVwxyz
TELEGRAM_ALLOWED_CHAT_IDS=[123456789]
ALERT_COOLDOWN_SECONDS=3600
STATE_DB_PATH=/home/sentinel/proxmox-ai-sentinel/data/sentinel_state.sqlite3
```

---

## 🤖 Uso

### 💻 Comandos CLI y Chat en Consola

```bash
# Indexar de forma incremental los ficheros .tf y .yml/.yaml del repositorio homelab
.venv/bin/python -m sentinel.main --index

# Ejecutar ronda de vigilancia determinista (sale en <1 s si todo está sano)
.venv/bin/python -m sentinel.main --check

# Hacer una pregunta en lenguaje natural desde terminal (salida JSON estructurada)
.venv/bin/python -m sentinel.main --ask "¿Cómo está jellyfin?"
.venv/bin/python -m sentinel.main --ask "¿Qué contenedor consume más RAM ahora mismo?"

# Abrir sesión de chat interactiva continua en consola (o --mock sin modelo/Proxmox)
.venv/bin/python scripts/chat_cli.py
.venv/bin/python scripts/chat_cli.py --mock

# Ejecutar diagnóstico puntual sobre un servicio o CTID (salida JSON DiagnosisReport)
.venv/bin/python -m sentinel.main --diagnose jellyfin
.venv/bin/python -m sentinel.main --diagnose 100

# Iniciar el servidor HTTP/SSE de consultas (/api/chat, /api/chat/stream y UI web)
.venv/bin/python -m sentinel.main --web

# Iniciar el bot interactivo de Telegram
.venv/bin/python -m sentinel.main --bot
```

### 🌐 API HTTP, Streaming SSE e Interfaz Web (`--web`)

Al ejecutar `python -m sentinel.main --web`, el agente levanta un servidor ligero en `http://<IP_IA_LXC>:8080` con soporte CORS (`WEB_CORS_ORIGINS`) y autenticación opcional mediante `Authorization: Bearer <WEB_API_TOKEN>`:

- **`GET /`**: Interfaz web autocontenida conectada por streaming SSE lista para consultar el homelab desde el navegador.
- **`GET /api/status`**: Devuelve en JSON la telemetría en tiempo real de todos los contenedores LXC.
- **`POST /api/chat`**: Respuesta completa en un único objeto JSON (`ChatAnswer`).
- **`POST /api/chat/stream`**: Flujo **Server-Sent Events (`text/event-stream`)** que emite eventos JSON (`meta`, `token`, `done`, `error`) palabra por palabra en tiempo real. Incluye `X-Accel-Buffering: no` para reverse proxies (Nginx/Caddy) y termina inmediatamente el subproceso `llama-cli` si el cliente cierra la conexión:

```bash
# Consulta JSON estándar
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Cuánta RAM tiene asignada media-lxc en Terraform?"}'

# Consulta en streaming SSE token a token
curl -N -X POST http://localhost:8080/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Qué contenedor consume más RAM ahora mismo?"}'
```

### 💬 Chat y Comandos en Telegram

- **Consulta libre (sin `/`):** Cualquier mensaje escrito directamente (*"¿Cómo está proxy-lxc?"*, *"¿Por qué falla sonarr?"*) se enruta automáticamente a `SentinelMonitor.ask()`.
- `/estado`: Consulta en paralelo la API de Proxmox y muestra CPU, RAM, Swap, Disco y alertas activas de todos los LXC en menos de 1 segundo (sin despertar al LLM).
- `/diagnostico <servicio|vmid>`: Recolecta telemetría, últimos errores deduplicados de `journalctl` y fragmentos relevantes de Terraform/Ansible, lanza `llama-cli` y devuelve causa raíz, evidencias y acciones recomendadas. Si no se indica objetivo, analiza automáticamente el primer contenedor con anomalías.
- `/indexar`: Ejecuta una re-indexación incremental SHA-256 del repositorio IaC.

### 📊 Benchmark de latencia y memoria

```bash
# Simulación sin modelo GGUF (útil en desarrollo)
python scripts/benchmark.py --mock

# Medición real en ia-lxc (mide latencia fría y pico RSS de llama-cli)
.venv/bin/python scripts/benchmark.py \
  --model /home/sentinel/models/Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf \
  --binary /home/sentinel/llama.cpp/build/bin/llama-cli \
  --format chatml \
  --threads 4
```

---

## 🧪 Tests

La suite completa consta de **28 tests** unitarios y asíncronos (sin requerir conexión a Proxmox, SSH ni modelo GGUF):

```bash
python -m pytest -v
```