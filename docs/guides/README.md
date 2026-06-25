# ASR configuration guides

Resilient STT does **not** embed ASR weights. You choose a backend by setting
**endpoint**, **model id**, and (when needed) **API key**. If you omit those
flags, the CLI **auto-detects** a backend in a fixed order (see below).

Use these guides for step-by-step setup. For every flag and env var, see
[cli.md](../cli.md).

| Guide | When to use | Default endpoint | Default `--model` |
| ----- | ----------- | ---------------- | ----------------- |
| [Local Qwen (bundled)](local-qwen-asr.md) | Zero setup; CPU / Apple Silicon | auto-start `:8002` | `Qwen/Qwen3-ASR-0.6B` |
| [vLLM Qwen](vllm-qwen-asr.md) | Linux + NVIDIA GPU, fastest local Qwen | `http://127.0.0.1:8001/v1` | `Qwen/Qwen3-ASR-1.7B` |
| [Other local HF models](hf-local-asr.md) | Whisper, etc. via vLLM or custom worker | your URL or `:8001` | you must pass `--model` |
| [HF Inference Endpoints](hf-inference-endpoints-asr.md) | Dedicated HF cloud GPU (OpenAI-compatible) | your `*.endpoints.huggingface.cloud` URL | deployment model id |
| [OpenAI](openai-asr.md) | Hosted Whisper / GPT transcribe | `https://api.openai.com/v1` | `whisper-1` |
| [OpenRouter](openrouter-asr.md) | Many hosted STT models via one API | `https://openrouter.ai/api/v1` | `openai/whisper-1` |
| [Custom endpoint](custom-asr-endpoint.md) | Non-HF proxies, corporate gateways | your URL | server-specific |

## How configuration works

Three knobs control ASR:

| Knob | CLI flag | Env var |
| ---- | -------- | ------- |
| Base URL | `--asr-endpoint` | `ASR_BASE_URL` or `ASR_ENDPOINT` |
| Model id | `--model` | — |
| Bearer token | — | `ASR_API_KEY`, or `OPENROUTER_API_KEY` / `OPENAI_API_KEY` |

When you **omit `--model`**, the orchestrator picks a default for the resolved
endpoint (table above). Pass `--model` explicitly to override.

After a run, check `asr_provider` and `asr_model` in `transcript.json` to
confirm what was used.

## Auto-detection order

When `--asr-endpoint`, `ASR_BASE_URL`, and `ASR_ENDPOINT` are all unset:

1. **vLLM** at `http://127.0.0.1:8001/v1` → default model `Qwen/Qwen3-ASR-1.7B`
2. **Existing local qwen-asr worker** at `http://127.0.0.1:8002/v1` → `Qwen/Qwen3-ASR-0.6B`
3. **OpenRouter** when `OPENROUTER_API_KEY` is set, reachable, and `--model` is omitted → `openai/whisper-1`
4. **OpenAI** when `OPENAI_API_KEY` is set, reachable, and `--model` is omitted → `whisper-1`
5. **Start bundled qwen-asr** on `:8002` (unless `--no-asr-fallback`) → `Qwen/Qwen3-ASR-0.6B`

**Local ASR always wins over cloud** when it responds. Hosted auto-detection
(steps 3–4) only runs when no local worker on `:8001` or `:8002` is reachable,
and you did not pass `--model` or a fixed ASR URL.

Use `--no-asr-fallback` to skip step 5 and require an explicit or already-running
ASR service.

## Hub vs serverless (Hugging Face)

| Path | Auto-detected? | Config |
| ---- | -------------- | ------ |
| **Local Hub load** (vLLM, qwen worker on `:8001`/`:8002`) | Yes — if those ports respond | Often no flags; see [hf-local-asr.md](hf-local-asr.md) |
| **HF Inference Endpoints** (dedicated cloud) | **No** | `--asr-endpoint` + `HF_TOKEN` / `ASR_API_KEY`; see [hf-inference-endpoints-asr.md](hf-inference-endpoints-asr.md) |
| **HF serverless Inference API** | **No** — not OpenAI-compatible | Not supported directly; use an endpoint or local vLLM |

OpenAI / OpenRouter hosted ASR is separate from Hugging Face; see their guides.

## Quick pick

| Your situation | Start here |
| -------------- | ---------- |
| Just installed; want it to work | [Local Qwen](local-qwen-asr.md) — run with no ASR flags |
| Linux machine with NVIDIA GPU | [vLLM Qwen](vllm-qwen-asr.md) |
| Other Hub model locally (Whisper, etc.) | [Other local HF models](hf-local-asr.md) |
| HF dedicated cloud endpoint | [HF Inference Endpoints](hf-inference-endpoints-asr.md) |
| Have an OpenAI API key | [OpenAI](openai-asr.md) |
| Want Chirp, Voxtral, or other hosted models | [OpenRouter](openrouter-asr.md) |
| Already run faster-whisper / custom server | [Custom endpoint](custom-asr-endpoint.md) |
