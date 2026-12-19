# Local Model Studio

[![License: PolyForm Strict 1.0.0](https://img.shields.io/badge/License-PolyForm%20Strict%201.0.0-blue.svg)](https://polyformproject.org/licenses/strict/1.0.0)
[![Status: Source-Available](https://img.shields.io/badge/Status-Source--Available%20(not%20open%20source)-orange.svg)](#license)
[![Copyright: All Rights Reserved](https://img.shields.io/badge/Copyright-All%20Rights%20Reserved-lightgrey.svg)](#license)

A local-first AI studio: streaming chat, an agentic workspace, image generation, and local web search — all running on your own machine against your own model files.

> **This project is source-available, not open source.** It is distributed under the **PolyForm Strict License 1.0.0**. You may download and use it for non-commercial purposes, but you may not modify, redistribute, or republish it without the author's written permission. See [License](#license).

---

## Table of contents

- [What it is](#what-it-is)
- [Features](#features)
- [Agentic tools](#agentic-tools)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Security notes](#security-notes)
- [License](#license)
- [Credits](#credits)

---

## What it is

**Local Model Studio** is a single-window, dark-themed web interface for running AI models entirely on your own hardware. It supports two model backends side by side:

- **OpenVINO GenAI** — for OpenVINO IR exports (`.xml` + `.bin` + tokenizer files), including vision-language exports (`openvino_vision_*` IR pairs).
- **llama.cpp (GGUF)** — for `.gguf` model files, served through a managed local `llama-server` process, with automatic `llama-server` discovery and optional multimodal projectors (`mmproj-*.gguf`).

Point it at your models, load one, and you get a complete workbench with no API keys, no cloud calls, and no telemetry. Everything binds to `127.0.0.1`.

---

## Features

### 💬 Chat

- Streaming responses with markdown rendering, syntax-highlighted code blocks, and per-message copy buttons.
- Per-message stats: completion tokens, tokens/second, elapsed seconds.
- Conversation history saved to `./chats/*.json` with search, rename, and delete.
- System prompt, temperature, top-p, max tokens, and a soft "reasoning budget" hint.
- PDF attachment support (bounded text extraction, up to 25 MB / 300 pages per upload).
- Image attachments for vision-capable models (OpenVINO VLM exports and GGUF models with a projector).
- OpenAI-compatible `/v1/chat/completions` and `/v1/models` endpoints.

### 🤖 Agentic mode

- The model can call local workspace tools directly.
- Tool calls appear as live activity cards in the chat, with a collapsible thinking panel.
- Sensitive actions (shell commands, git operations) require your approval via a confirmation dialog before they run.
- Follow-up messages stay inside the same agent session.
- An **Environment Helper** dialog asks for missing details (paths, credentials, etc.) before the agent proceeds.
- A dedicated **Agent Settings** pane exposes the workspace root, context readout, and live tool-event log.

### 🛠 Workspace

- File browser with a workspace-scoped root and up to 2,000 files.
- Inline code editor with language-aware syntax highlighting and a **save** button.
- **Run** support for Python and C++:
  - Python runs via the workspace virtual environment (`.venv`) if present, otherwise the host interpreter.
  - C++ is compiled with `clang++`/`g++` (`-std=c++20`) and executed.
  - Programs are interactive: you can type input into a running process and read its output live.
  - **No time limit** on runs; output is capped at 2 MB per session.
- **Preview** support for HTML, CSS, JavaScript, and TypeScript inside a sandboxed `<iframe>` with a strict Content-Security-Policy.
- Syntax checking via `python -m ast`, `g++ -fsyntax-only`, `node --check`, or `tsc --noEmit` depending on the file type.
- One-click workspace virtual environment creation (`/api/workspace/venv`).
- Workspace root configurable via `settings.json` or the folder picker; all paths are resolved inside the workspace root and reject `..` traversal.

### 🖼 Image generation

- Text-to-image, image-to-image, and mask-based inpainting.
- Adjustable width, height, steps, CFG scale, seed, sampler, and checkpoint.
- Optional **seamless tiling** and **Tiled Diffusion** (tile size is probed from the running backend's `script-info`).
- A brush-based **mask editor** with adjustable brush size, draw/erase modes, and a clear button.
- Works against any local AUTOMATIC1111 / Forge / ComfyUI-compatible `/sdapi/v1/*` endpoint (default `http://127.0.0.1:7860`).
- Backend crash recovery: if the connection drops mid-generation, the app probes the backend and either retries once or reports a clear "likely out of memory" message.

### 🔍 Web search

- Local **SearXNG** integration for the agent's `web_search` tool.
- Three search modes: **general**, **news**, and **research** (news/research filter out shopping, coupon, and sponsored results).
- A background supervisor keeps SearXNG running: it detects an already-running instance, starts one via Docker Compose if a compose file is present, or launches a local source checkout (`searx/webapp.py`) as a child process.
- Optional manual configuration via `/api/search/config`.

### 🎛 Model management

- Load and unload OpenVINO or GGUF models without restarting the server.
- Real load telemetry: current model, backend, device, context size, vision support, and active llama.cpp options.
- Device probing and **smoke inference** for OpenVINO devices (a tiny one-element Add graph is compiled and run before a real model loads).
- Automatic `llama-server` discovery on startup (PATH, common install locations, and an optional full-drive scan).
- Manual override for `llama-server`, GGUF multimodal projector, OpenVINO IR file or folder, and Hugging Face model folders.
- Automatic projector fallback: if llama.cpp refuses a multimodal projector, the model loads text-only and a note explains why.

### 📝 Chat history

- One JSON file per conversation under `./chats/`.
- List, create, load, save, and delete conversations via `/api/chats`.
- Each record stores both what the model saw (`history`) and what the user saw (`view`), so tool results are preserved across reloads.

### 📄 PDF attachments

- Uploaded PDFs are parsed with `pypdf` and converted to plain text for model context.
- Bounded to 25 MB per file, 300 pages, and 350,000 characters per attachment.
- Encrypted PDFs are rejected with a clear message; scanned PDFs with no selectable text are reported, not OCR'd.

### 👁 Vision

- OpenVINO VLMPipeline exports accept images in the newest user turn.
- GGUF models accept images when a matching `mmproj-*.gguf` projector is loaded.
- Text-only models reject image attachments with a clear error instead of silently dropping them.

### 🎨 Design

- Single token-based CSS theme shared across every view.
- Low-cost, reduced-motion-friendly animation throughout.
- Fully responsive: two-column desktop layout collapses to a stacked single column on narrow screens.

---

## Agentic tools

The agent has access to **6 tool groups** (verified against `/api/services`). Each group maps to one or more local HTTP routes on the Model Studio server.

| # | Tool group | What it does | Route(s) |
|---|---|---|---|
| 1 | **`web_search`** | Query the local SearXNG instance. Supports `general`, `news`, and `research` modes with optional time range. | `GET /api/search` |
| 2 | **`fetch_url`** | Fetch the text content of a URL for the model to read. Local-network and loopback targets are blocked unless `LMS_ALLOW_LOCAL_FETCH=1`. | `GET /api/tools/fetch` |
| 3 | **`workspace_files`** | Read, list, and search files inside the workspace root. Read is bounded to 2 MB per file and 200 lines per chunk. Includes a syntax-only linter. | `GET /api/tools/list_directory`<br>`GET /api/tools/read_file`<br>`GET /api/tools/search_codebase`<br>`GET /api/tools/lint` |
| 4 | **`code_create`** | Create or overwrite a file in the workspace. Supported languages: Python, C++, HTML, CSS, JavaScript, TypeScript. Extension must match the declared language. | `POST /api/workspace/create` |
| 5 | **`code_run`** | Run a Python or C++ file as an interactive session (stdin/stdout bridged to the chat). HTML/CSS/JS/TS return a sandboxed preview instead. | `POST /api/workspace/run`<br>`GET /api/workspace/run/{session_id}`<br>`POST /api/workspace/run/{session_id}/input`<br>`POST /api/workspace/run/{session_id}/stop` |
| 6 | **`shell_and_git`** | Run shell commands in the workspace and perform git operations. Both require user confirmation in the UI before the route is called. Package installation (`pip install`, `npm install`, etc.) is done through shell commands. | `POST /api/tools/shell`<br>`POST /api/tools/git` |

The `/api/services` endpoint reports how many of these groups are registered and returns `"6 of 6 local tool groups registered"` when the server is fully wired up. Model compliance with the tool protocol depends on the selected model.

---

## Architecture

```text
┌──────────────────────────┐        ┌──────────────────────────────┐
│  chat.html + studio.css  │◀──────▶│  server.py (FastAPI, 127.0.0.1)│
│  (browser UI, vanilla)   │  HTTP  │  • /v1/chat/completions      │
└──────────────────────────┘        │  • /api/*  (model, tools,    │
                                    │    workspace, image, chat,   │
                                    │    search, services, runtime)│
                                    └──────────┬───────────────────┘
                                               │
              ┌────────────────────────────────┼────────────────────────────────┐
              │                                │                                │
              ▼                                ▼                                ▼
   ┌──────────────────┐              ┌──────────────────┐              ┌──────────────────┐
   │ OpenVINO GenAI   │              │ llama-server.exe │              │  Local image API │
   │ LLMPipeline /    │              │ (GGUF, llama.cpp │              │  (A1111 / Forge  │
   │ VLMPipeline      │              │  subprocess)     │              │  / ComfyUI)      │
   └──────────────────┘              └──────────────────┘              └──────────────────┘
              │                                │
              ▼                                ▼
   ┌──────────────────┐              ┌──────────────────┐
   │ SearXNG          │              │ Workspace root   │
   │ (Docker or local │              │ (files, .venv,   │
   │  source checkout)│              │  .build output)  │
   └──────────────────┘              └──────────────────┘
```

- **`server.py`** — FastAPI app on `127.0.0.1:8080` (override with `LMS_PORT`). Serves `chat.html` at `/`, exposes the REST API, manages model processes, and runs background supervisors for `llama-server` discovery and SearXNG.
- **`chat.html`** — single-page front end (HTML + CSS + vanilla JS). All views live in one file.
- **`studio.css`** — the complete token-based theme for the front end.
- **`settings.json`** — persisted workspace root and workspace name.
- **`chats/`** — one JSON file per saved conversation.
- **`logs/`** — `searxng.log` when a local SearXNG source checkout is launched.
- **`workspace/`** — default workspace root; holds user files, `.venv/`, and `.build/`.
- **`models/`** — default model directory for OpenVINO exports (override with `LMS_MODEL_DIR`).

---

## Requirements

- **Python 3.10+** on the machine running `server.py`.
- **FastAPI** and **Uvicorn** (`pip install fastapi uvicorn`).
- **Pydantic** (comes with FastAPI).
- **`openvino` and `openvino-genai`** — only if you load OpenVINO models.
- **`numpy`** — required for OpenVINO smoke inference and VLM image tensors.
- **`pypdf`** — only if you attach PDFs.
- **`llama-server`** (`llama-server.exe` on Windows) — only if you load GGUF models. It is discovered automatically, or you can point at it manually.
- **`tkinter`** — required for the native file pickers.
- **Docker Desktop** — optional; only if you want the app to auto-start a Dockerized SearXNG.
- **A C++ compiler** (`clang++` or `g++`) — only for C++ run/syntax check.
- **`node` / `tsc`** — only for JavaScript/TypeScript preview and syntax check.

Nothing is required from the network at runtime. All model inference, search, and image generation happen against local endpoints.

---

## Quick start

1. **Install dependencies**

   ```bash
   pip install fastapi uvicorn openvino openvino-genai numpy pypdf
   ```

2. **Place the files**

   Put `server.py`, `chat.html`, `studio.css`, and `settings.json` in the same folder. A default `settings.json` looks like this:

   ```json
   {
     "workspace": "A:\\LocalAI\\LMS\\00-Testing Workspace",
     "workspace_name": "00-Testing Workspace"
   }
   ```

   - `workspace` is the folder the Workspace tab and the agent's file tools operate on. It is created if it does not exist.
   - `workspace_name` is the display label shown in the Workspace header.
   - Delete the `workspace` key or set it to `""` to fall back to `./workspace`.

3. **Run the server**

   ```bash
   python server.py
   ```

   The server binds to `127.0.0.1:8080` by default. Open `http://127.0.0.1:8080` in a browser.

4. **Load a model**

   - **OpenVINO:** *Model Station → Load model → OpenVINO folder* (or *OpenVINO XML*). The folder must contain `openvino_model.xml` + matching `.bin`, or `openvino_vision_*` IR pairs for VLMs.
   - **GGUF:** *Model Station → Load model → GGUF file*. `llama-server` is discovered automatically; use *Change llama-server* to pick one manually.

5. **Optional: connect the image backend**

   Start AUTOMATIC1111, Forge, or ComfyUI with `--api` enabled, listening on `http://127.0.0.1:7860` (or set `LMS_IMAGE_API`). The status pill in the Image tab turns green when it is reachable.

6. **Optional: connect SearXNG**

   - Put a Docker Compose file at `./SearXNG/docker-compose.yml` (or set `SEARXNG_COMPOSE_FILE`), or
   - Put a SearXNG source checkout at `./SearXNG` containing `searx/webapp.py` (or set `LMS_SEARXNG_DIR`), or
   - Run SearXNG yourself on `http://127.0.0.1:8888` (or set `SEARXNG_URL`).

   The supervisor keeps it running in the background.

---

## Configuration

All configuration is via environment variables and `settings.json`. Nothing is stored in a database.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `LMS_PORT` | `8080` | Port the FastAPI server listens on (loopback only). |
| `LMS_MODEL_DIR` | `./models` | Default directory for OpenVINO exports. |
| `LMS_DEFAULT_DEVICE` | `AUTO` | Default OpenVINO device (`CPU`, `GPU`, `NPU`, `AUTO`). |
| `LLAMA_DEVICE` | *(empty)* | Default llama.cpp `--device` value (e.g. `Vulkan0`, `CUDA0`). Empty lets llama.cpp choose. |
| `LLAMA_SERVER_PATH` | *(empty)* | Explicit `llama-server` path. |
| `LLAMA_CPP_DIR` / `LLAMA_HOME` | *(empty)* | Root of a llama.cpp build; `llama-server` is looked for in common subpaths. |
| `LMS_SCAN_ROOTS` | *(empty)* | `os.pathsep`-separated list of folders to scan for `llama-server` instead of the user's home. |
| `LMS_FULL_DISK_SCAN` | *(empty)* | Set to `1` to scan every local drive on Windows, or `/` elsewhere. |
| `LMS_IMAGE_API` | `http://127.0.0.1:7860` | Default image-generation API URL. |
| `SEARXNG_URL` | `http://127.0.0.1:8888` | Default SearXNG URL. |
| `SEARXNG_COMPOSE_FILE` | *(empty)* | Path to a `docker-compose.yml` for SearXNG. |
| `LMS_SEARXNG_DIR` | *(empty)* | Path to a SearXNG source checkout containing `searx/webapp.py`. |
| `LMS_SEARXNG_PYTHON` | *(empty)* | Python interpreter with SearXNG's dependencies (defaults to `sys.executable`). |
| `LMS_DOCKER_DESKTOP` | auto-detected | Path to `Docker Desktop.exe` / `Docker.app`. |
| `LMS_ALLOW_LOCAL_FETCH` | *(empty)* | Set to `1` to allow `fetch_url` to reach loopback / RFC1918 addresses. Disabled by default to prevent SSRF against the host. |
| `LMS_NGRAM_SPEC_TYPE` | `ngram-simple` | Value passed to `--spec-type` when n-gram lookup decoding is enabled. |
| `CXX` | *(empty)* | Explicit C++ compiler path. If empty, `clang++`, `g++`, and `c++` are probed in order. |

### `settings.json`

```json
{
  "workspace": "A:\\LocalAI\\LMS\\00-Testing Workspace",
  "workspace_name": "00-Testing Workspace"
}
```

- `workspace` — absolute path to the folder the Workspace tab and agent tools operate on.
- `workspace_name` — display label shown in the Workspace header.

Both keys are written back to disk when you change the workspace via the UI (*Workspace → Change folder*).

### Runtime state directory

| Folder | Purpose |
|---|---|
| `./chats/` | One `{id}.json` per saved conversation. |
| `./logs/` | `searxng.log` when a local SearXNG source checkout is launched. |
| `./workspace/` | Default workspace root. Holds user files, `.venv/`, and `.build/`. |
| `./models/` | Default directory for OpenVINO model folders. |

---

## Security notes

Local Model Studio is designed to be run on a single machine by a single user. Keep these in mind:

- **Loopback only.** The server binds to `127.0.0.1` and is not intended to be exposed to a network. Do not put it behind a public reverse proxy.
- **Workspace sandboxing.** Every workspace tool resolves paths inside the configured workspace root and rejects `..` traversal. It cannot read or write arbitrary files outside that root.
- **Confirmation gates.** Shell commands and git operations that change state require an explicit confirmation dialog in the UI before the route is called.
- **SSRF protection.** `fetch_url` and the image API reject non-local URLs unless explicitly allowed. `LMS_ALLOW_LOCAL_FETCH=1` unlocks loopback/RFC1918 targets for `fetch_url` at your own risk.
- **No telemetry.** Nothing is sent to third parties.
- **Code execution is real.** The Run feature executes Python and C++ files and bridges stdin/stdout. Treat anything the agent can run as code you are willing to run yourself.

---

## License

**Copyright © 2026 Shivansh Kokate. All rights reserved.**

This project is licensed under the **PolyForm Strict License 1.0.0**.

- **Source-available, not open source.** This project is **not** OSI-approved open source. The source code is published so you can read and evaluate it.
- **What you may do:** download, view, and run the software for **non-commercial purposes** (personal, educational, and research use).
- **What you may not do** without the copyright holder's express written permission:
  - **Modify** the software or create derivative works.
  - **Distribute, copy, republish, or sublicense** the software or any part of it.
  - Use the software for **commercial purposes**.

For the full terms, see the `LICENSE` file in this repository or the canonical text at:

> **https://polyformproject.org/licenses/strict/1.0.0**

If you would like to use this project for commercial purposes, or to modify or redistribute it, you must obtain a separate license from the copyright holder. Contact: **shivanshkokate13929@gmail.com**.

### Third-party components

This project depends on third-party software that is **not** covered by the PolyForm Strict license and remains under its own terms:

- **OpenVINO** and **OpenVINO GenAI** — Apache-2.0.
- **llama.cpp** — MIT.
- **FastAPI** and **Uvicorn** — MIT / BSD.
- **SearXNG** — AGPL-3.0.
- **AUTOMATIC1111 / Forge / ComfyUI** (image backends) — their respective licenses.
- Any model weights you load — their respective model cards.

You are responsible for complying with those licenses when you use this app.

---

## Credits

- Built with [FastAPI](https://fastapi.tiangolo.com/) and [Uvicorn](https://www.uvicorn.org/).
- Model inference by [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) and [llama.cpp](https://github.com/ggml-org/llama.cpp).
- Web search by [SearXNG](https://github.com/searxng/searxng).
- Image backend protocol compatible with [AUTOMATIC1111 stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui).

---

<p align="center">
  <sub>Local Model Studio — Copyright © 2026 Shivansh Kokate. Licensed under PolyForm Strict 1.0.0. Source-available, not open source. All rights reserved.</sub>
</p>
