# iex0-audio

Local Gradio interface for **text-to-audio** and **audio-to-audio** generation on Apple Silicon. Sibling to [`iex0-3d`](https://github.com/00cyre/iex0-3d) — same one-command launch (`just dev`), same subprocess-isolated runs, timestamped output directories. Built for generating game sound effects and ambience.

## Quick start

First time:

```bash
hf auth login         # required for gated repos (Stable Audio family)
./bootstrap.sh        # installs `just` if missing, then runs `just dev`
```

After that:

```bash
just dev              # launches the UI at http://127.0.0.1:7860
```

`just dev` runs a pre-flight against every model preset so you know up front which ones you can actually use. Inaccessible repos won't block launch — the UI still works for the presets you do have access to.

Optional: pull in Stable Audio 3 (ships from GitHub, not PyPI):

```bash
just sync-sa3
```

## Models

The preset dropdown drives everything — adding a model is one entry in `engine/presets.py`. Seven presets ship today; switching presets re-renders the slider bounds and toggles the audio-to-audio button based on each model's capabilities.

| Preset | I/O | A2A | Steps · cfg | Notes |
|---|---|---|---|---|
| `stable-audio-open-1.0` (default) | stereo 44.1 kHz · ≤47 s | native | 100 · 7.0 | Mature, best-tuned, gated on HF. **Recommended for production.** |
| `audioldm2` | mono 16 kHz · ~30 s | — | 200 · 3.5 | Alt timbre. 1.1 B params. |
| `audioldm2-large` | mono 16 kHz · ~30 s | — | 200 · 3.5 | 1.5 B params; slower, richer. |
| `audioldm2-music` | mono 16 kHz · ~30 s | — | 200 · 3.5 | Music-trained variant of audioldm2. |
| `stable-audio-3-medium` | stereo 44.1 kHz · up to ~6 min | init-audio variation | 8 · 1.0 | 2 B params. Standalone package (`just sync-sa3`). Gated. |
| `stable-audio-3-small-sfx-base` | stereo 44.1 kHz · ≤60 s | init-audio variation | 50 · 7.0 | 0.6 B SFX-tuned base model. Gated. Intended for fine-tuning. |
| `ace-step-1.5` | stereo 48 kHz · songs up to ~4 min | — | 50 · 7.0 | MIT license. Music/song-focused. `trust_remote_code`. Experimental on MPS. |

### Quality notes

In our testing on Apple Silicon (MPS, fp16):

- **`stable-audio-open-1.0` produces the cleanest results out of the box** for SFX and ambience. It's been in `diffusers` long enough that the MPS path is well-validated, the scheduler and dtype handling are stable, and the text encoder (T5) tolerates terse prompts.
- **Stable Audio 3 (medium / small-sfx-base) on Mac is rougher**. The standalone `stable_audio_3` package was built and benchmarked on CUDA; the MPS path hasn't received the same polish. Even after tuning steps and cfg_scale, outputs were noticeably less coherent than SA1. The small-sfx-base variant is also explicitly described upstream as a base model intended for fine-tuning, not direct generation. Expect to circle back when Stability merges SA3 into diffusers.
- Audio-to-audio works cleanly on SA1 via `initial_audio_waveforms`. SA3 exposes both `init_audio` (noise-mix variations) and `inpaint_audio` (window regeneration); we wire up the noise-mix path.

## Gated repos

Most Stability AI models are gated. The pre-flight check tells you per-preset which are accessible:

```
→ Checking HF model access as <your-username>
  ✓ stable-audio-open-1.0  (stabilityai/stable-audio-open-1.0)
  ✗ stable-audio-3-medium  (stabilityai/stable-audio-3-medium) — access not granted
      visit https://huggingface.co/stabilityai/stable-audio-3-medium and click 'Request access'
  …
```

Stability approvals are usually instant. Once granted, the next `just dev` will show ✓.

## Layout

```
iex0-audio/
├── justfile, bootstrap.sh, scripts/check.sh, scripts/check_models.py
├── pyproject.toml
├── engine/
│   ├── base.py                AudioEngine ABC + GenerationResult dataclass
│   ├── device.py              pick_device() — MPS → CUDA → CPU
│   ├── presets.py             preset registry (name, factory, hf_repo, caps)
│   ├── audio_io.py            WAV/MP3/FLAC/OGG/M4A loader
│   ├── diffusers_stable_audio.py
│   ├── diffusers_audioldm2.py
│   ├── stability_audio3.py
│   └── transformers_acestep.py
├── main.py                    CLI (subprocess target of webui.py)
├── webui.py                   Gradio app
└── outputs/webui/<timestamp>/
    ├── input.mp3 | .wav | …   source clip with original extension (A2A only)
    ├── output.wav             primary output
    ├── output_1.wav … _9.wav  extra variations when --num-waveforms > 1 (up to 10)
    ├── meta.json              prompt, params, device, sample rate, timings
    └── run.log                full subprocess stdout
```

## UI features

- **Multi-format source upload** on the A2A tab: WAV, MP3, FLAC, OGG, OGA, M4A, AAC, AIFF, OPUS. The file is snapshotted into the run directory with its original extension preserved; decoding goes through `engine.audio_io.load_audio` which tries `soundfile` first and falls back to `librosa` for formats `libsndfile` can't handle on your system.
- **Up to 10 variations per run.** Each variation gets its own audio player with built-in waveform scrub + download. Pre-rendered slots hide cleanly when you only ask for fewer.
- **Subprocess-isolated runs.** Each generation spawns `python main.py …` as a fresh process — one crash doesn't kill the UI, MPS memory is fully reclaimed between runs, and `run.log` captures everything for debugging.
- **Capability-driven sliders.** Switching the preset dropdown re-renders the duration slider bounds, default steps, default cfg, and toggles the A2A "Generate" button based on each preset's `supports_a2a` flag.

## CLI

The webui shells out to `main.py`; you can call it directly:

```bash
uv run python main.py t2a \
  --preset stable-audio-open-1.0 \
  --prompt "footsteps on wet stone, reverberant cave" \
  --negative-prompt "Low quality." \
  --duration 10 \
  --num-waveforms 4 \
  --output-dir outputs/cli/$(date +%s)

uv run python main.py a2a \
  --preset stable-audio-open-1.0 \
  --source path/to/clip.mp3 \
  --prompt "same rhythm but on dry leaves" \
  --duration 10 \
  --strength 0.7 \
  --output-dir outputs/cli/$(date +%s)
```

## Adding a new model

1. Write `engine/<your_module>.py` subclassing `AudioEngine`. Implement `load()`, `text_to_audio()`, and optionally `audio_to_audio()`.
2. Register an entry in `engine/presets.py` with the HF repo id, capability hints, and a factory.
3. That's it — `main.py`, `webui.py`, and `scripts/check_models.py` pick it up automatically.

## Dependencies

The base set is managed by `uv` from `pyproject.toml`. Stable Audio 3 is the one exception: its upstream `pyproject.toml` pins `torch==2.7.1+cu126` which can't resolve on macOS, so `just sync-sa3` installs it `--no-deps` from GitHub and supplements the missing runtime deps (`einops`, `einops-exts`) in our venv. The wrapper module (`engine/stability_audio3.py`) raises a clear `ImportError` until that's done.

## Hardware

Built and tested on Apple Silicon with ≥32 GB unified memory. MPS detected automatically; `pick_device()` falls back to CUDA then CPU if MPS isn't available.
