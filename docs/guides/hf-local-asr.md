# STT with other local Hugging Face ASR models

Use any **Hugging Face Hub** speech-to-text model that you run **locally** (or on
your own GPU box) behind an **OpenAI-compatible** HTTP server. Resilient STT does
not download or load ASR weights itself — your server does, usually via
`from_pretrained` or vLLM.

This guide covers models **other than** the bundled Qwen defaults. For those,
see [local-qwen-asr.md](local-qwen-asr.md) and [vllm-qwen-asr.md](vllm-qwen-asr.md).

## Requirements

Your ASR server must expose:

| Route | Purpose |
| ----- | ------- |
| `GET {base}/v1/models` | Health probe (required before the pipeline runs) |
| `POST {base}/v1/audio/transcriptions` | Multipart upload (OpenAI shape) |

The orchestrator sends **16 kHz mono WAV** chunks. Prefer `verbose_json` responses
with segment and word timestamps. Contract details:
[workers/README.md](../../workers/README.md).

## Configuration

| Setting | Value |
| ------- | ----- |
| Endpoint | `--asr-endpoint URL` or `ASR_BASE_URL` / `ASR_ENDPOINT` |
| Model id | `--model org/model-id` — must match what **your server** was started with |
| Token | Usually not needed for local HTTP; use `ASR_API_KEY` if your proxy requires auth |

**Always pass `--model`** with the exact Hub repo id (e.g.
`openai/whisper-large-v3`). If you omit it on a custom URL, resilient-stt
defaults to `Qwen/Qwen3-ASR-1.7B`, which is wrong for Whisper or other backends.

### Auto-detection

Arbitrary Hub models are **not** auto-detected. Auto-detection only probes:

- `http://127.0.0.1:8001/v1` (vLLM — whatever model you started)
- `http://127.0.0.1:8002/v1` (bundled qwen worker)

To use another model, **start your server first**, then either:

- Run it on `:8001` or `:8002` so the probe finds it, **or**
- Set `--asr-endpoint` to your URL.

Local HTTP ASR **always wins** over OpenAI/OpenRouter when it responds, even if
API keys are set. See [README.md](README.md#auto-detection-order).

## Option A — vLLM (recommended for GPU)

[vLLM](https://docs.vllm.ai/en/latest/serving/online_serving/speech_to_text/)
serves many Hub ASR models with an OpenAI-compatible API.

Example — Whisper on port 8001:

```bash
pip install "vllm[audio]"   # or use workers/qwen_vllm_service/.venv

vllm serve openai/whisper-large-v3 \
  --host 127.0.0.1 \
  --port 8001
```

Run resilient-stt:

```bash
resilient-stt \
  --audio data/input/meeting.mp3 \
  --output data/output/meeting \
  --asr-endpoint http://127.0.0.1:8001/v1 \
  --model openai/whisper-large-v3 \
  --language en
```

Other examples (check [vLLM ASR docs](https://docs.vllm.ai/en/latest/serving/online_serving/speech_to_text/) for support):

- `openai/whisper-large-v3-turbo`
- `Qwen/Qwen3-ASR-1.7B` (see [vllm-qwen-asr.md](vllm-qwen-asr.md))

vLLM downloads weights from the Hub when the server **starts** (first time =
network fetch; later runs use the local cache).

## Option B — Bundled qwen worker with a different Qwen model

The bundled worker uses the `qwen-asr` package. Start it with another supported
model id:

```bash
python scripts/bootstrap_qwen_asr_fallback.py \
  --model Qwen/Qwen3-ASR-0.6B
```

Or pass `--model` when the orchestrator auto-starts the worker (last resort in
auto-detection). Weights load from the Hub on the **first transcription request**.

## Option C — Custom wrapper (faster-whisper, whisper.cpp, NeMo, …)

Implement or deploy a small HTTP service that maps OpenAI's transcription API to
your backend. Placeholders in this repo:

- [whisper_openai_service](../../workers/whisper_openai_service/README.md)
- [parakeet_openai_service](../../workers/parakeet_openai_service/README.md)

Point resilient-stt at your server:

```bash
resilient-stt \
  --audio data/input/meeting.mp3 \
  --output data/output/meeting \
  --asr-endpoint http://127.0.0.1:9000/v1 \
  --model large-v3
```

Use whatever model string your wrapper expects.

## Hugging Face token (`HF_TOKEN`)

| Use | Needed for ASR? |
| --- | --------------- |
| **Gated ASR models** on Hub | Often yes — export `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) in the environment **where the ASR server runs**, not only in resilient-stt |
| **Public ASR models** (Whisper, Qwen3-ASR) | Usually no |
| **pyannote diarization** in resilient-stt | Yes (gated) — separate from ASR; see [cli.md](../cli.md#diarization) |

Resilient-stt reads `HF_TOKEN` for **diarization only**. Your vLLM or qwen worker
process inherits the shell environment when you start it manually; for the
auto-started qwen worker, set `HF_TOKEN` in `.env` before running `resilient-stt`
so the subprocess can download gated weights.

## Verify before a full run

```bash
curl -s http://127.0.0.1:8001/v1/models
```

Must return HTTP 2xx. Then run a short clip with `--skip-diarization --repair false`
for a quick ASR-only test.

## Licenses

Hub models have different licenses (Apache-2.0, MIT, CC, research-only, etc.).
Check each model card before commercial use.

## Related

- [Custom OpenAI-compatible endpoint](custom-asr-endpoint.md)
- [HF hosted inference](hf-inference-endpoints-asr.md) — dedicated endpoints in HF cloud
- [ASR guides index](README.md)
