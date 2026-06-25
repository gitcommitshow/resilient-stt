# STT with OpenAI

Use OpenAI's [Audio API](https://platform.openai.com/docs/guides/speech-to-text)
for hosted transcription. The orchestrator sends 16 kHz mono WAV chunks via
multipart `POST /v1/audio/transcriptions`.

## Defaults

| Setting | Value |
| ------- | ----- |
| Endpoint | `https://api.openai.com/v1` |
| Default `--model` | `whisper-1` |
| API key | `OPENAI_API_KEY` (or `ASR_API_KEY`) |

When `OPENAI_API_KEY` is set, repair defaults (`gpt-4o-mini`) are also filled
automatically unless you disable repair.

## Auto-detect (no local ASR)

Hosted OpenAI is tried only when **no** worker responds on `:8001` or `:8002`,
you **omit `--model`**, and you did not set `ASR_BASE_URL` / `ASR_ENDPOINT`.

```bash
# .env
OPENAI_API_KEY=sk-...

resilient-stt \
  --audio data/input/speech.wav \
  --output data/output/openai \
  --no-asr-fallback \
  --skip-diarization
```

`--no-asr-fallback` prevents the CLI from starting the bundled qwen worker if
OpenAI is unreachable. Omit it if you are fine with local fallback when the API
is down.

Default model: **`whisper-1`** (word + segment timestamps via `verbose_json`).

## Explicit endpoint

```bash
resilient-stt \
  --audio data/input/speech.wav \
  --output data/output/openai \
  --asr-endpoint https://api.openai.com/v1 \
  --model whisper-1 \
  --skip-diarization
```

## Other OpenAI transcription models

Pass any model id your account supports:

| Model | Timestamps |
| ----- | ---------- |
| `whisper-1` | Word + segment (default) |
| `gpt-4o-transcribe` | Text only |
| `gpt-4o-mini-transcribe` | Text only |
| `gpt-4o-transcribe-diarize` | Speaker labels in response |

Text-only models set `weak_timestamps`; the pipeline may run optional alignment.

Example:

```bash
resilient-stt \
  --audio data/input/speech.wav \
  --output data/output/openai \
  --asr-endpoint https://api.openai.com/v1 \
  --model gpt-4o-mini-transcribe
```

## Environment variables

| Variable | Purpose |
| -------- | ------- |
| `OPENAI_API_KEY` | Enables auto-detect and repair presets |
| `ASR_API_KEY` | Override Bearer token for ASR only |
| `ASR_BASE_URL` | Fix endpoint instead of auto-detect |

## Related

- [ASR guides index](README.md)
- [OpenRouter](openrouter-asr.md) — tried before OpenAI when both keys are set
- [CLI reference](../cli.md)
