---
name: MLX Cohere Backend
overview: Add an Apple Silicon–only optional `mlx` extra and a new MLX Cohere Transcribe 2 backend (mirroring `cohere_backend.py`) that maps `mlx-audio` STT output into the existing whisper-timestamped schema, then wire it through `load_model` / `transcribe_timestamped` / CLI / live with unit tests and a short README note.
todos:
  - id: deps-mlx-extra
    content: Move mlx-audio out of core deps; add darwin-arm64 optional `mlx` extra with pinned mlx + Neywa-Labs mlx-audio git rev
    status: completed
  - id: mlx-backend-module
    content: Create mlx_cohere_backend.py (aliases, lazy load, generate, schema map, temp WAV handling)
    status: completed
  - id: wire-transcribe-cli
    content: Wire load_model / transcribe_timestamped / CLI (--backend mlx*, --transcript-mode alias) with MLX-before-Cohere auto-detect
    status: completed
  - id: wire-live-process
    content: Route MLX in live_backends (before Cohere substring); update process_recordings _hf_backends
    status: completed
  - id: tests-readme
    content: Add test_mlx_cohere_backend.py mocks + README Apple Silicon usage note
    status: completed
isProject: false
---

# Integrate MLX Cohere Transcribe 2 Backend

## Context

Batch backends already follow a sibling-module pattern ([`whisper_timestamped/cohere_backend.py`](whisper_timestamped/cohere_backend.py), [`crisper_backend.py`](whisper_timestamped/crisper_backend.py)) with early returns in [`transcribe_timestamped`](whisper_timestamped/transcribe.py) and branches in [`load_model`](whisper_timestamped/transcribe.py). Live dispatches separately via [`live_backends.py`](whisper_timestamped/live_backends.py).

`mlx-audio` is currently a **core** unused dep in [`pyproject.toml`](pyproject.toml) (`mlx-audio>=0.6.10`). Installed mlx-audio 0.6.10 already exposes:

```python
from mlx_audio.stt import load
model = load(model_id)
result = model.generate(audio, language=..., transcript_mode=..., word_timestamps=True)
# STTOutput: .text, .segments[{start,end,text,words[{word,text,start,end}]}], .language
```

Transformers Cohere stays on aliases like `cohere-transcribe-2` → `CohereLabs/...`. MLX uses distinct aliases/`nativ-community/...` so the two backends do not collide.

## Dependency changes ([`pyproject.toml`](pyproject.toml))

- **Remove** `"mlx-audio>=0.6.10"` from core `dependencies` so Linux/Windows CUDA/CPU envs stay unaffected.
- **Add** optional group `mlx` with Apple Silicon markers:

```toml
mlx = [
  "mlx==0.32.4; sys_platform == 'darwin' and platform_machine == 'arm64'",
  "mlx-audio @ git+https://github.com/Neywa-Labs/mlx-audio.git@972abd575e6ac0e52026c4ced37bca1624ca50c7; sys_platform == 'darwin' and platform_machine == 'arm64'",
]
```

- Refresh lock via `uv lock` / verify `uv sync --extra mlx` on darwin-arm64 after implementation.

## New module: [`whisper_timestamped/mlx_cohere_backend.py`](whisper_timestamped/mlx_cohere_backend.py)

Mirror [`cohere_backend.py`](whisper_timestamped/cohere_backend.py) (flat sibling module; no new `backends/` package).

**Aliases / detection**

| Input | Resolves to |
|-------|-------------|
| `cohere-transcribe-2-mlx`, `cohere-transcribe-2-8bit` | `nativ-community/cohere-transcribe-2.0-8bit` |
| any `nativ-community/cohere-transcribe-2.0*` | pass-through (4/5/6-bit, bf16, nano MLX variants) |

API surface:
- `is_mlx_cohere_model_name(name)`, `resolve_mlx_cohere_model_id(name)`
- `MlxCohereTranscribeAsTimestamped` wrapper + `is_mlx_cohere_model(model)`
- `load_mlx_cohere_model(name)` — lazy `from mlx_audio.stt import load`; clear `ImportError` if missing mlx-audio / not Apple Silicon
- `map_mlx_stt_to_result(stt_output, *, language=..., remove_punctuation_from_words=...)` — normalize words to `{text, start, end, confidence}` (prefer `word["text"]`, else `word["word"]`; default `confidence=1.0` if absent); build `segments` with `id/start/end/text/words`; top-level `language` = returned value, else requested language, else `"auto"`
- `transcribe_mlx_cohere(model, audio, *, language, transcript_mode, ...)` — accept file path or NumPy/Torch 16 kHz arrays; if generate needs a path, write a temp WAV and delete it in `finally`
- Reuse [`apply_vad_time_offset`](whisper_timestamped/cohere_backend.py) from the Cohere module (import; do not duplicate)

## Wire batch path ([`whisper_timestamped/transcribe.py`](whisper_timestamped/transcribe.py))

```mermaid
flowchart TD
  loadModel[load_model name]
  mlxCheck{is_mlx_cohere_model_name?}
  cohereCheck{is_cohere_model_name?}
  mlxLoad[load_mlx_cohere_model]
  cohereLoad[load_cohere_model]
  other[existing backends]
  loadModel --> mlxCheck
  mlxCheck -->|yes auto or backend mlx| mlxLoad
  mlxCheck -->|no| cohereCheck
  cohereCheck -->|yes| cohereLoad
  cohereCheck -->|no| other
```

- In `load_model` / string-model resolution: **check MLX before Cohere**. Auto-select when alias/`nativ-community/...` and backend is default openai. Explicit backends: `"mlx"`, `"mlx-cohere"`, `"mlx-audio"`.
- In `transcribe_timestamped`: early path like Cohere — VAD via `remove_non_speech`, `transcribe_mlx_cohere(...)`, `apply_vad_time_offset`, attach `speech_activity`.
- Transcript mode: reuse kwarg `cohere_transcript_mode` for both Cohere and MLX (same verbatim/clean semantics).
- CLI: extend `--backend` choices; add `--transcript-mode` as an argparse alias of `--cohere_transcript_mode` (same `dest`) so either flag works; update `--model` help with MLX aliases.

## Live / watcher / make_subtitles

- [`live_backends.py`](whisper_timestamped/live_backends.py): in `resolve_live_backend_kind`, check `is_mlx_cohere_model_name` **before** Cohere / `"cohere-transcribe" in name` fallback (otherwise `cohere-transcribe-2-8bit` / `-mlx` would incorrectly hit transformers Cohere). Add `MlxCohereLiveEngine` wrapping `load_mlx_cohere_model` + `transcribe_mlx_cohere` → `_segments_from_timestamped_result`.
- [`live.py`](whisper_timestamped/live.py): no new required flags; model string alone selects MLX. Optional help-text mention.
- [`watcher.py`](whisper_timestamped/watcher.py) / [`make_subtitles.py`](whisper_timestamped/make_subtitles.py): no model loading today — leave unchanged; they stay compatible because they never route model ids. Batch GUI/`process_recordings` benefit automatically once `load_model` auto-detects MLX ids (add `"mlx"` / `"mlx-cohere"` to `_hf_backends` skip-local-cache list in [`scripts/process_recordings.py`](scripts/process_recordings.py) when those backends are passed).

**Out of scope:** PyQt model dropdown / preferences changes (existing combo is transformers Cohere-only).

## Tests ([`tests/test_mlx_cohere_backend.py`](tests/test_mlx_cohere_backend.py))

Follow [`tests/test_cohere_backend.py`](tests/test_cohere_backend.py) with mocks only (no HF downloads):

1. Alias resolution → `nativ-community/cohere-transcribe-2.0-8bit`; pass-through for other `nativ-community/cohere-transcribe-2.0*` ids.
2. Schema mapping: `word` → `text`, full `{text, language, segments[].words[{text,start,end,confidence}]}`.
3. VAD offset via shared `apply_vad_time_offset`.
4. Missing `mlx_audio` / non-Apple-Silicon → clear error (`ImportError` / `RuntimeError`).
5. Live kind: `resolve_live_backend_kind("cohere-transcribe-2-8bit") == "mlx"` (and transformers Cohere aliases unchanged).

## Docs ([`README.md`](README.md))

Add a short section after Optional Cohere Transcribe 2:

```bash
uv sync --extra mlx
whisper_timestamped --model cohere-transcribe-2-8bit audio.wav
# or: --model nativ-community/cohere-transcribe-2.0-8bit --backend mlx
```

Note Apple Silicon + `--transcript-mode` / `--cohere_transcript_mode` verbatim|clean.