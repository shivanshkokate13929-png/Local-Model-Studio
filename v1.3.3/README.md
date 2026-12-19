# Local Model Studio

A local web chat for running language models on your own computer. Local Model Studio serves a browser UI from a small Python server and runs models through [llama.cpp](https://github.com/ggml-org/llama.cpp) (GGUF files) and optionally [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) (OpenVINO exports). The app itself does not send your conversations to a cloud service.

## Features

- **Chat** with streaming replies, Markdown and syntax-highlighted code, saved conversations, and attachments (text and code files, PDFs with extracted text, and images for vision-capable models).
- **Search modes** for the web search tool:
  - **General**: the usual mix of web results.
  - **News**: news results only. Shopping, coupon and sponsored-looking results are removed, and the newest items come first. Defaults to the past week.
  - **Deep research**: the model plans sub-questions, searches several times, opens the most relevant sources with `fetch_url`, notes what each says, and writes a report with numbered citations. Searches and page fetches are capped by a budget (8 searches and 12 page fetches by default).
- **Workspace folder you choose.** Point the file and shell tools at any folder with **Choose folder…**. The choice is remembered in `settings.json`. **Use default** returns to the built-in `workspace/` folder.
- **Model tools**, one per reply, each with flat parameters:

  | Tool | What it does | Approval |
  | --- | --- | --- |
  | `web_search` | Search through the local SearXNG instance (in the chosen search mode). | No |
  | `fetch_url` | Read the text of a public web page. | No |
  | `list_directory` | Show the folder tree of the workspace (depth 1 to 4). | No |
  | `read_file` | Read a file by line range (80 lines by default). | No |
  | `search_codebase` | Find text across the workspace, optionally limited by extension. | No |
  | `lint_check` | Check syntax of a Python, C++, JavaScript or TypeScript file without running it. | No |
  | `code_create` | Create a file in the workspace. | No |
  | `code_run` | Run a Python or C++ file, or preview HTML, CSS, JavaScript or TypeScript. | Yes, for Python and C++ |
  | `run_shell` | Run a shell command in the workspace, with a timeout, or in the background. | Yes |
  | `install_package` | Install a pip package into the workspace virtual environment, or an npm package. | Yes |
  | `git_status`, `git_diff` | Show the repository status or the diff. | No |
  | `git_commit` | Stage all changes and commit them with a one-line message. | Yes |
  | `list_processes`, `kill_process` | List or stop background processes started by `run_shell`. | Yes, for stopping |
  | `ask_user` | Ask you a question and wait for your answer. | No |

  Tool output is trimmed to about 3,000 characters (keeping the start and the end) before it goes back to the model, so small models are not flooded.
- **Vision encoders for GGUF models**: a GGUF language model with a separate safetensors vision encoder can be given its image input. **Convert vision encoder (safetensors)…** turns the encoder folder into a projector file that llama-server loads with `--mmproj`. See *GGUF language model with a separate vision encoder* below.
- **Hugging Face models**: safetensors folders (text-only or multimodal, with a vision encoder) are converted to OpenVINO with **Convert Hugging Face model…**. Multimodal models keep their vision encoder, so image input still works after conversion. See *Hugging Face safetensors models* below.
- **Agent mode**: give it a goal, and it plans, reads, edits and runs commands in your workspace folder, one tool call at a time. It works with any loaded model (GGUF or OpenVINO). It saves its progress to `PLAN.md` and `SCRATCHPAD.md`, and resets the model's history from those files when the context gets full. See *Agent mode* below.
- **Image Studio**: text-to-image, image-to-image and masked inpainting through a local AUTOMATIC1111-compatible API.
- **GPU only**: every model is loaded onto the GPU. CPU, AUTO and NPU requests are overridden and the override is reported. A GGUF load is refused if llama.cpp reports that no layers reached the GPU, so nothing silently runs on the CPU.
- **Runtime controls**: context size, llama.cpp threading, batch sizes, KV-cache types, flash attention and n-gram decoding.
- **Settings kept**: the sidebar values, search mode, agent options and Markdown preview are stored in your browser and come back after a page reload. Changes are applied to a loaded model only when you press Apply or load it.

## Requirements

- Python 3.10 or newer (the server was tested on Python 3.12).
- A llama.cpp `llama-server` build (see below) for GGUF models.
- Optional: OpenVINO and openvino-genai for OpenVINO models.
- Optional: a local SearXNG instance for web search (needed by the search modes).
- Optional: AUTOMATIC1111 (or a compatible API) for Image Studio.
- Optional: PyTorch, transformers and optimum-intel, only to convert Hugging Face models (`requirements-convert.txt`).
- Optional: a llama.cpp source checkout (for `convert_hf_to_gguf.py`), only to convert a vision encoder for a GGUF model. Its converter needs its own requirements, listed in the checkout as `requirements/requirements-convert_hf_to_gguf.txt`.
- Optional: Git, Node.js (for JavaScript and TypeScript checks), a C++ compiler, and npm, if you want those tools.
- The browser loads Markdown and code-highlighting libraries from a CDN, so the first page load needs internet access.

## Quick start

```bash
git clone https://github.com/<your-account>/local-model-studio.git
cd local-model-studio
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python server.py
```

Open **http://127.0.0.1:1304** in your browser.

### Get llama.cpp

Download a prebuilt `llama-server` for your hardware from the [llama.cpp releases page](https://github.com/ggml-org/llama.cpp/releases). Pick a build that matches your accelerator, for example a Vulkan build for most Windows GPUs, a CUDA build for NVIDIA cards, or a CPU build if you have no supported GPU.

The server looks for `llama-server` (`llama-server.exe` on Windows) in this order:

1. The path in the `LLAMA_SERVER_PATH` environment variable.
2. The folders named in `LLAMA_CPP_DIR` or `LLAMA_HOME`.
3. Your `PATH`.
4. Common locations next to `server.py` (such as `./llama.cpp/build/bin`), the current folder, and `~/llama.cpp`.
5. Your home folder, searched in the background. `LMS_SCAN_ROOTS` changes where this background search looks.

You can always choose the executable yourself with **Change llama-server…** in the sidebar.

### Get models

- **GGUF**: any `.gguf` file. Use **Choose GGUF model…** and select it. If a single `mmproj-*.gguf` sits next to the model, it is used automatically as the vision projector.
- **Hugging Face safetensors (text or multimodal)**: a folder with `config.json` and `.safetensors` files is not a GGUF file or an OpenVINO export, so it cannot be loaded directly. Use **Convert Hugging Face model…**, choose the folder, and pick a weight format. The app reports whether the folder is multimodal and names the vision weights it found. Conversion writes an OpenVINO model into `models/converted/`, then loads it. See *Hugging Face safetensors models* below.
- **OpenVINO**: install `requirements-openvino.txt`, then choose an exported model folder (one containing an `.xml` file and its matching `.bin` weights, plus the tokenizer files). Vision-language exports are detected automatically.

Models can live anywhere on your computer. The `models/` folder in the project is only the default location for file pickers.

### Set up SearXNG (for web search)

Run SearXNG with Docker Compose. Put its `docker-compose.yml` in a `SearXNG/` folder next to `server.py`, or point `SEARXNG_COMPOSE_FILE` at it. Map the SearXNG container to a host port other than 1304 (8888 is the default), and enable JSON output in its `settings.yml` for best results. Model Studio starts the stack when it is not already running and checks it in the background. Without SearXNG, the chat still works, but search returns an error.

### Choose a workspace

Open the **Workspace** tab and click **Choose folder…** to pick the project the file, shell and git tools should work in. Use **Use default** to return to the built-in `workspace/` folder. Your choice is saved in `settings.json`. If that folder is later missing, the app falls back to the default and prints a message in the console.

To create a Python environment for the workspace, use **Create project venv**. `install_package` installs pip packages into that environment and needs it to exist.

### Hugging Face safetensors models

Conversion uses optimum-intel's OpenVINO exporter. Install its requirements once:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-convert.txt
```

Then, in the sidebar, choose **Convert Hugging Face model…** and select the model folder. The folder must contain `config.json` and `.safetensors` weights.

- **Multimodal models** (a vision encoder is found in the config or the weights) are exported with the `image-text-to-text` task. The vision encoder is written as its own OpenVINO model, which the app's vision pipeline loads, so image attachments keep working.
- **Text-only models** are exported with the text-generation task.
- **Weight format**: `int4` is the smallest and fastest to start, `int8` is a balance, and `fp16` is the largest and closest to the original.
- **Output**: `models/converted/<name>-<format>/`. The converted model loads automatically when conversion finishes.
- **Cancel** stops the exporter and removes the partial output. A failed conversion also removes its output and shows the last lines of the exporter log.
- **Limits**: the exporter must support the model's architecture. Conversion does not enable `trust_remote_code`, so a model that needs custom Python code will fail instead of running that code. Large models need a lot of RAM while converting. A GGUF language model with a separate safetensors vision encoder is a different case and is not handled by this conversion.

### GGUF language model with a separate vision encoder

Some setups keep the language model as a GGUF file and the vision encoder as safetensors weights in their own folder. llama-server cannot read the encoder directly. It needs a projector GGUF, which it loads with `--mmproj`.

1. In the sidebar, choose **Choose llama.cpp source…** and select a llama.cpp source checkout (the folder that contains `convert_hf_to_gguf.py`). The choice is saved in `settings.json`. You can also set `LLAMA_CPP_SOURCE`.
2. Install the converter's requirements from that checkout: `pip install -r <llama.cpp>/requirements/requirements-convert_hf_to_gguf.txt`. The app checks for `torch` and `numpy` and names what is missing.
3. Load the GGUF language model, then choose **Convert vision encoder (safetensors)…** and select the encoder folder. The folder must contain `config.json` and the vision `.safetensors` weights. Pick the precision (`f16` is the default).

The app stages the encoder files, runs llama.cpp's converter in projector mode (`--mmproj`), and writes `models/converted/mmproj-<name>-<precision>.gguf`. It then attaches the projector to the loaded language model and reloads it, so image attachments work. Cancel stops the converter and removes the partial file.

Limits: the projector must match the language model it was made for, and the app cannot check that for you. Use an encoder that belongs to the same model family as the language model. The encoder architectures supported are the ones in your llama.cpp checkout. A projector stays attached to the model it was converted for. Loading a different GGUF model later uses that model's own discovered projector, or none.

### Agent mode

Open the **Agent** tab, write a goal, and press **Start agent**. The agent works in the workspace folder you chose.

- **Tools**: `read_file` (numbered lines), `replace_lines` (line-range edits), `list_directory`, `search_codebase`, `update_plan` (writes `PLAN.md`), `write_scratchpad` (writes `SCRATCHPAD.md`), and `run_terminal`. Terminal output is cut to 6,000 characters, keeping the start and the end.
- **Approvals**: terminal commands ask first by default. File edits are applied without asking unless you tick *Ask before each file edit*. A denied action is reported back to the model, which then picks another approach.
- **Any model**: the agent writes tool calls as text tags, which every model can produce. Models that return native `tool_calls` are also accepted. The loop does not depend on one model's chat template.
- **Context resets**: the prompt prefix (system prompt, project tree, goal) stays the same between steps, so llama.cpp can reuse its cache. When the history reaches the reset point, the agent asks the model to save `PLAN.md`, then rebuilds the history from `PLAN.md` and `SCRATCHPAD.md`. If the model does not save its plan, the reset happens on the next step anyway. The reset point is capped at 85% of the loaded model's context size, and you can lower it in the tab.
- **Limits**: the agent stops after 60 steps, after three failed tool calls in a row, or when you press **Stop**. It works inside the workspace folder only: paths that leave it are refused. A terminal command is not sandboxed and can still reach beyond the folder, so keep the approval on for commands you have not read.
- **Quality**: smaller models make more tool-format mistakes. The app reports each failed call so the model can recover, but a small model may need a more specific goal. Loading a model with at least 16,384 tokens of context gives the agent room to work.

## Configuration

Settings are read from environment variables. None are required.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LMS_PORT` | `1304` | Port for the web UI (the server always listens on 127.0.0.1). |
| `LLAMA_SERVER_PATH` | (unset) | Full path to a `llama-server` executable. |
| `LLAMA_CPP_DIR`, `LLAMA_HOME` | (unset) | A llama.cpp folder to search for `llama-server`. |
| `LLAMA_DEVICE` | (empty) | llama.cpp GPU device name passed to `--device` (for example `Vulkan0`, `CUDA0`). Empty uses the first GPU that the build lists. |
| `LMS_MODEL_DIR` | `./models` | Folder checked for an OpenVINO model at startup and used as the file picker's starting point. |
| `LMS_SCAN_ROOTS` | (unset) | Folders (separated by your OS path separator) to search for `llama-server` in the background. |
| `LMS_FULL_DISK_SCAN` | (unset) | Set to `1` to search every local drive on Windows, or `/` elsewhere. Slow; off by default. |
| `LMS_ALLOW_LOCAL_FETCH` | (unset) | Set to `1` to let `fetch_url` open addresses on this computer or a private network. Off by default. |
| `LMS_NGRAM_SPEC_TYPE` | `ngram-simple` | Speculative-decoding type used when n-gram lookup is enabled. |
| `SEARXNG_URL` | `http://127.0.0.1:8888` | Local SearXNG address. Must be `http` on `127.0.0.1`, `localhost` or `::1`. |
| `SEARXNG_COMPOSE_FILE` | (unset) | Docker Compose file that starts SearXNG. |
| `LMS_SEARXNG_DIR` | (unset) | SearXNG source checkout (a folder containing `searx/webapp.py`). |
| `LMS_SEARXNG_PYTHON` | current Python | Python interpreter that has SearXNG's dependencies installed. |
| `LMS_DOCKER_DESKTOP` | platform default | Docker Desktop app to open when SearXNG needs Docker. |
| `LMS_IMAGE_API` | `http://127.0.0.1:7860` | Default address of the local image-generation API. |
| `CXX` | (unset) | C++ compiler to use for the workspace runner and `lint_check`. Otherwise `clang++`, `g++` or `c++` is used from `PATH`. |

### GPU placement

Models are always loaded onto the GPU. For a GGUF model the app starts llama-server with `--n-gpu-layers all` and the GPU device name, then reads llama.cpp's own report of where the layers went:

- **Layers on the GPU**: the load succeeds, and the sidebar shows how many layers were offloaded.
- **No layers on the GPU**: the load is stopped and the error says so. The model is not kept on the CPU.
- **No report**: the load succeeds, and the sidebar says that GPU placement could not be confirmed.
- **No GPU listed by the build**: the load is refused. Use a llama-server build with a GPU backend (Vulkan, CUDA or HIP).

OpenVINO models are loaded with the GPU device as well, with no AUTO fallback.

## Security and safety

- **Local only.** The server binds to `127.0.0.1`. Do not change it to a public address. Actions that change anything use JSON POST requests, which browsers will not send from other websites without a permission check the server does not grant.
- **Approval before anything that changes things.** The page asks you before a model runs Python or C++, runs a shell command, installs a package, makes a git commit, or stops a process. Declining returns a message to the model, so it does not claim the action happened.
- **Commands are not sandboxed.** Shell commands and programs run with your user-account permissions. The workspace is only the starting folder: a command can still use absolute paths. Read each command before you approve it.
- **Background processes are tracked.** `run_shell` in background mode records the process, and `kill_process` can stop only those processes. Background processes are stopped when the server shuts down.
- **Page fetching is restricted.** `fetch_url` accepts only `http` and `https` addresses without embedded credentials. It refuses addresses on this computer or private networks (checked for the first address and for every redirect), and it reads at most about 1.5 MB. A determined DNS trick could still get around the address check, so keep `LMS_ALLOW_LOCAL_FETCH` off unless you need it.
- **Promotion filtering is a heuristic.** News and deep-research searches drop results that look like shopping, coupon or sponsored pages. It is a filter based on domains and wording, so it can miss some promotions and can remove a real article by mistake.
- **Browser previews are isolated.** HTML, CSS, JavaScript and TypeScript previews run in an iframe with a Content-Security-Policy that blocks network access.
- **Workspace paths are contained.** File tools accept only relative paths inside the workspace. Hidden folders, `node_modules`, `__pycache__`, `dist` and `build` are skipped by listing and search. Git commits never include the tool's scratch folder (`.build`) or the workspace virtual environment (`.venv`).
- **Model output and web content are data.** Tool results are presented to the model as data, and the tool guidance tells it not to follow instructions found inside files or web pages. A model can still be misled, so review what it asks you to approve.

## Acknowledgements

The tool-calling guidance this project follows (flat tool schemas, one tool per turn, strict tool blocks, truncated tool output, and a clear stop condition) is **Written by Qwen**. Local Model Studio adapts it to its own tag-based tool protocol rather than strict JSON mode, because the model's replies are also shown to you as text, and a JSON-only mode would force every reply into JSON.

## Troubleshooting

- **"Vision projector … was refused by llama.cpp"**: the projector file is not one this llama.cpp build accepts for this model (llama.cpp reports "please use a valid vl gguf mmproj"). The model still loads and answers text, without images. Choose or convert a projector that matches the model, or press **Use text only (remove projector)** to stop trying the file.
- **"Stopped after 3 failed tool calls"**: the model repeated a tool call that failed. The banner shows the last error. Try again, or use a model that follows the tool format.
- **Device "Vulkan0" or another GPU is not offered**: check the device list in the sidebar. Only backend ids such as `Vulkan0` or `CUDA0` count as devices. Log lines from `llama-server --list-devices` are ignored.
- **"llama-server was not found"**: choose the executable with **Change llama-server…**, or set `LLAMA_SERVER_PATH`.
- **The file picker does not open**: the native pickers use Tkinter. Install the Tkinter package for your Python (on Linux it is usually a separate `python3-tk` package).
- **C++ programs do not run**: install `clang++` or `g++` and make sure it is on `PATH`. On Windows, MinGW-w64 provides `g++`.
- **"The image API closed the connection while generating"**: the backend dropped the request. The app checks whether the backend is still answering. If it is not, the backend most likely crashed or ran out of memory, so look at its console window for the error. If it is, the app retries once. Each request's size and settings are printed to the server console, so you can match a failure to the backend's own log.
- **"The agent stopped after three failed tool calls"**: the last error is shown in the banner. Try again with a more specific goal, or use a model that follows the tool format more reliably.
- **"The agent will reset its history often"**: the loaded model's context is smaller than 16,384 tokens. Load it again with a larger context size.
- **Search says it could not reach SearXNG**: start SearXNG (see above) or check `SEARXNG_URL`. Use the **Test** button in the sidebar.
- **`install_package` says to create the virtual environment**: use **Create project venv** in the Workspace tab first.
- **`git_commit` says the workspace is not a repository**: open a terminal in the workspace folder and run `git init`. The app does not create repositories for you.
- **Port already in use**: set `LMS_PORT` to another number and restart.
- **"Multimodal Hugging Face model … Use Convert Hugging Face model…"**: the folder is a safetensors model. Convert it (the message is expected, not an error in the folder).
- **"Set the llama.cpp source folder first"**: choose the llama.cpp checkout in the sidebar (or set `LLAMA_CPP_SOURCE`).
- **"No vision encoder weights were found in that folder"**: choose the folder that holds the encoder's safetensors, not the language model folder.
- **"llama.cpp's converter stopped with code …"**: the log in the sidebar shows the converter's message. The usual cause is an encoder architecture this llama.cpp version does not support.
- **"Conversion needs these Python packages"**: install `requirements-convert.txt` into the Python that runs `server.py`.
- **Conversion failed with "architecture … is not supported"**: the installed optimum-intel does not support this model yet. Upgrade optimum-intel and transformers, or use a model that has an OpenVINO export.
- **OpenVINO is not detected**: check that `openvino` and `openvino-genai` are installed in the same Python environment you use to run `server.py`.

## Project layout

```
server.py                  FastAPI backend: model runtime, tools, SearXNG and image API bridges
chat.html                  Single-file web interface (served by server.py)
requirements.txt           Core dependencies
requirements-openvino.txt  Optional OpenVINO dependencies
requirements-convert.txt   Optional dependencies for converting Hugging Face models
PLAN.md, SCRATCHPAD.md     Written by the agent into the workspace folder (created at runtime)
models/                    Default model folder (contents are not tracked by git)
models/converted/          OpenVINO models produced by Convert Hugging Face model… (created at runtime)
settings.json              Saved choices such as the workspace folder (created at runtime)
chats/                     Saved conversations (created at runtime)
workspace/                 Default project folder, its venv, and tool scratch files (created at runtime)
logs/                      Logs such as the SearXNG log (created at runtime)
```

## Status

The project is developed primarily on Windows. The backend (API, workspace and shell tools, git and install helpers, page fetching, search filtering and the venv setup) has been tested on Linux, and the interface has been checked in headless Chromium, including the tool parser. Windows and macOS are supported by the code, but the GGUF and OpenVINO model paths have not been exercised end to end on every platform. The deep-research loop depends on the model following the tool protocol, so results vary by model. Tool calls are read even when the model leaves out the closing tag, uses a bare tool name, or wraps the call in a code fence; the call itself is then hidden from the reply. The Hugging Face conversion and the vision-encoder projector have been checked for detection, job handling, cancellation, failure cleanup, staging and attaching the projector to llama-server, using stand-ins for the exporter and for llama.cpp's converter. Neither has yet been run on a real multimodal model. If a conversion fails, the log shown in the app is the first thing to check. Please open an issue if you find a platform-specific problem.

## License

No license has been chosen yet. Add a `LICENSE` file before publishing or accepting contributions.
