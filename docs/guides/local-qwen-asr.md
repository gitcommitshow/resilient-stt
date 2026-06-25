# STT with local Qwen (bundled worker)

The default path when you install resilient-stt and run a transcription with no
ASR flags. Works on **CPU** and **Apple Silicon (MPS)** without an NVIDIA GPU.

## Defaults

| Setting | Value |
| ------- | ----- |
| Endpoint | `http://127.0.0.1:8002/v1` (auto-started) |
| Default `--model` | `Qwen/Qwen3-ASR-0.6B` |
| API key | not required |

## Minimal run

```bash
resilient-stt \
  --audio data/input/meeting.mp3 \
  --output data/output/meeting \
  --language hi
```

On first use the CLI creates an isolated worker venv under
`~/.cache/resilient-stt/qwen-transformers-worker/`, downloads `qwen-asr` and
model weights, then serves on port **8002**. Expect slow inference on CPU;
MPS is faster on Mac but still much slower than CUDA vLLM.

Smoke test without diarization or repair:

```bash
resilient-stt \
  --audio data/input/meeting.mp3 \
  --output data/output/meeting \
  --skip-diarization \
  --repair false
```

## When auto-detection uses this backend

The bundled worker is used when:

- You did not set `--asr-endpoint` or `ASR_BASE_URL` / `ASR_ENDPOINT`, **and**
- Nothing responds on `:8001` (vLLM) or `:8002` (existing worker), **and**
- Hosted OpenRouter/OpenAI auto-detection did not apply (or keys are unset), **and**
- You did not pass `--no-asr-fallback`

See [README.md](README.md#auto-detection-order) for the full priority list.

## Override the model

```bash
resilient-stt \
  --audio data/input/meeting.mp3 \
  --output data/output/meeting \
  --asr-endpoint http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen3-ASR-0.6B
```

Use whatever model id the qwen-asr worker was started with.

## Start the worker manually (optional)

From a git checkout:

```bash
python scripts/bootstrap_qwen_asr_fallback.py --install-only
python scripts/bootstrap_qwen_asr_fallback.py
```

Then run resilient-stt **without** `--no-asr-fallback`; step 2 in auto-detection
finds the existing worker on `:8002`.

On Apple Silicon, if forced-alignment timestamps fail, restart with
`--no-aligner` (text-only ASR, more reliable on MPS). Details:
[qwen_transformers_service README](../../src/resilient_stt/workers/qwen_transformers_service/README.md).

## Disable auto-start

Require a running or explicit ASR service (no bundled worker):

```bash
resilient-stt \
  --audio data/input/meeting.mp3 \
  --output data/output/meeting \
  --no-asr-fallback
```

Use this when you rely on [vLLM](vllm-qwen-asr.md), [OpenAI](openai-asr.md), or
[OpenRouter](openrouter-asr.md) and do not want the CLI to spawn qwen-asr.

## Related

- [ASR guides index](README.md)
- [CLI reference — ASR flags](../cli.md#asr)
- [Worker HTTP contract](../../workers/README.md)
