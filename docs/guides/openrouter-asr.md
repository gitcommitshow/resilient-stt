# STT with OpenRouter

Use [OpenRouter STT](https://openrouter.ai/docs/guides/overview/multimodal/stt)
for hosted models (Whisper, Chirp, Voxtral, and others) through one API.
Requests use JSON + base64 audio at `POST /api/v1/audio/transcriptions`.

## Defaults

| Setting | Value |
| ------- | ----- |
| Endpoint | `https://openrouter.ai/api/v1` |
| Default `--model` | `openai/whisper-1` |
| API key | `OPENROUTER_API_KEY` (or `ASR_API_KEY`) |

OpenRouter responses are **text-only** (no segment timestamps). The pipeline
sets `weak_timestamps=True` and may run optional alignment automatically.

When `OPENROUTER_API_KEY` is set, repair defaults are also filled unless you
disable repair. OpenRouter presets take precedence over OpenAI when both keys
are set.

## Auto-detect (no local ASR)

```bash
# .env
OPENROUTER_API_KEY=sk-or-...

resilient-stt \
  --audio data/input/speech.wav \
  --output data/output/openrouter \
  --no-asr-fallback \
  --skip-diarization
```

Conditions: no local ASR on `:8001`/`:8002`, no `--model`, no fixed ASR URL.
Default model: **`openai/whisper-1`**.

## Explicit endpoint and model

**Default Whisper via OpenRouter:**

```bash
resilient-stt \
  --audio data/input/speech.wav \
  --output data/output/openrouter \
  --asr-endpoint https://openrouter.ai/api/v1 \
  --model openai/whisper-1 \
  --skip-diarization
```

**Google Chirp:**

```bash
resilient-stt \
  --audio data/input/speech.wav \
  --output data/output/openrouter/chirp \
  --asr-endpoint https://openrouter.ai/api/v1 \
  --model google/chirp-3 \
  --skip-diarization \
  --repair false
```

**Mistral Voxtral:**

```bash
resilient-stt \
  --audio data/input/speech.wav \
  --output data/output/openrouter \
  --asr-endpoint https://openrouter.ai/api/v1 \
  --model mistralai/voxtral-mini-transcribe \
  --skip-diarization \
  --repair false
```

Browse [speech-to-text models](https://openrouter.ai/collections/speech-to-text-models)
and pass the slug to `--model`. `--prompt` is ignored by OpenRouter STT.

## Music / non-speech

OpenRouter models often work better with VAD disabled:

```bash
resilient-stt \
  --audio data/input/music.wav \
  --output data/output/music \
  --asr-endpoint https://openrouter.ai/api/v1 \
  --model google/chirp-3 \
  --no-vad \
  --enhance-audio \
  --skip-diarization
```

## Environment variables

| Variable | Purpose |
| -------- | ------- |
| `OPENROUTER_API_KEY` | Enables auto-detect and repair presets |
| `ASR_API_KEY` | Override Bearer token for ASR |
| `ASR_BASE_URL` | Fix endpoint (e.g. `https://openrouter.ai/api/v1`) |

## Related

- [ASR guides index](README.md)
- [OpenAI](openai-asr.md)
- [CLI reference](../cli.md)
