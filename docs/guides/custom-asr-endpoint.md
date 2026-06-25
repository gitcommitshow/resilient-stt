# STT with a custom OpenAI-compatible endpoint

Point resilient-stt at **any** server that implements the worker transcription
contract: multipart upload to `POST /v1/audio/transcriptions`, preferably
returning `verbose_json` with word/segment timestamps.

Examples: faster-whisper wrappers, self-hosted vLLM on another port, corporate
proxies, remote GPU boxes, or [HF Inference Endpoints](hf-inference-endpoints-asr.md).

For **other Hub models you run locally** (Whisper via vLLM, custom workers), see
[hf-local-asr.md](hf-local-asr.md).

## Configuration

| Setting | How to set |
| ------- | ---------- |
| Endpoint | `--asr-endpoint URL` or `ASR_BASE_URL` / `ASR_ENDPOINT` |
| Model id | `--model ID` — must match what **your server** expects |
| API key | `ASR_API_KEY` if the server requires auth |

When you set an explicit endpoint and **omit `--model`**, the default is
**`Qwen/Qwen3-ASR-1.7B`** unless the URL is OpenAI or OpenRouter (those use
`whisper-1` / `openai/whisper-1`). Always pass `--model` if your server uses
a different id.

## Example

```bash
resilient-stt \
  --audio data/input/meeting.mp3 \
  --output data/output/meeting \
  --asr-endpoint http://192.168.1.50:8080/v1 \
  --model large-v3 \
  --language en
```

The endpoint must respond to `GET {base}/v1/models` before the pipeline runs.

## HTTP contract

The orchestrator sends **16 kHz mono WAV** chunks. Your service should accept
the same fields as OpenAI's transcription API. Full details:

[workers/README.md](../../workers/README.md)

Bundled reference implementations:

| Worker | Default port |
| ------ | ------------ |
| [qwen_vllm_service](../../workers/qwen_vllm_service/README.md) | `:8001` |
| [qwen_transformers_service](../../src/resilient_stt/workers/qwen_transformers_service/README.md) | `:8002` |

## Fix endpoint via environment

```bash
# .env
ASR_BASE_URL=http://my-asr.internal:9000/v1
ASR_API_KEY=optional-bearer-token

resilient-stt \
  --audio data/input/meeting.mp3 \
  --output data/output/meeting \
  --model my-model-id
```

CLI `--asr-endpoint` overrides `ASR_BASE_URL`.

## Related

- [Local Hugging Face ASR models](hf-local-asr.md)
- [HF Inference Endpoints (hosted)](hf-inference-endpoints-asr.md)
- [ASR guides index](README.md)
- [CLI reference — ASR](../cli.md#asr)
- [Design — external ASR](../design.md)
