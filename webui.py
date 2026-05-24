"""Local web UI for iex0-audio. Text-to-audio and audio-to-audio across multiple
Hugging Face models, with subprocess isolation per run.

Two tabs:
  T → A: text-to-audio
  A → A: audio-to-audio (only enabled for presets with supports_a2a=True)
"""
from __future__ import annotations

import datetime
import re
import shutil
import subprocess
import sys
from pathlib import Path

import gradio as gr

from engine import get_preset, list_presets

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs" / "webui"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

MAX_VARIATIONS = 10  # upper bound on the variations slider and number of preview slots

# Phase progress weights — same pattern as iex0-3d/webui.py:23-29
PHASES = [
    ("setup",    "Loading model",       0.00, 0.30),
    ("generate", "Generating audio",    0.30, 0.95),
    ("save",     "Saving",              0.95, 1.00),
]
TQDM_RE = re.compile(r"^(.+?):\s+(\d+)%\|")


def _progress_html(overall: float, label: str) -> str:
    pct = max(0, min(100, int(overall * 100)))
    return (
        f"<div style='font-family:sans-serif;font-size:14px;color:#ddd;margin-bottom:4px'>{label}</div>"
        f"<div style='background:#222;border-radius:4px;overflow:hidden;height:18px'>"
        f"<div style='width:{pct}%;height:100%;background:linear-gradient(90deg,#3a7bd5,#5cba76);"
        f"transition:width .3s'></div></div>"
        f"<div style='font-family:sans-serif;font-size:11px;color:#888;margin-top:2px'>{pct}%</div>"
    )


def _parse_progress(line: str, phase_key: str) -> tuple[str, float] | None:
    m = TQDM_RE.match(line)
    if not m:
        return None
    desc = m.group(1).strip()
    sub_pct = int(m.group(2)) / 100.0
    phase = next((p for p in PHASES if p[0] == phase_key), None)
    if phase is None:
        return None
    _, label, start, end = phase
    overall = start + (end - start) * sub_pct
    return (f"{label} — {desc} ({int(sub_pct * 100)}%)", overall)


def _make_output_dir() -> Path:
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = OUTPUT_ROOT / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _no_change_audio_updates() -> list:
    """Don't touch the audio components during streaming progress updates."""
    return [gr.update() for _ in range(MAX_VARIATIONS)]


def _final_audio_updates(saved_paths: list[str]) -> list:
    """Reveal one player per generated waveform, hide the rest."""
    updates = []
    for i in range(MAX_VARIATIONS):
        if i < len(saved_paths):
            label = "Variation 1" if len(saved_paths) == 1 else f"Variation {i+1}"
            updates.append(gr.update(value=saved_paths[i], visible=True, label=label))
        else:
            updates.append(gr.update(value=None, visible=False))
    return updates


def _stream_subprocess(cmd: list[str], out_dir: Path):
    """Spawn main.py, stream stdout into a progress widget. Yields tuples of
    (progress_html, log_text, audio_update_1, ..., audio_update_N)."""
    log_lines = [f"$ {' '.join(cmd)}", ""]
    log_file = out_dir / "run.log"
    phase_key = "setup"
    saved_paths: list[str] = []

    yield (_progress_html(0.0, "Starting…"), "\n".join(log_lines), *_no_change_audio_updates())

    with log_file.open("w") as logf:
        logf.write("\n".join(log_lines) + "\n")
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        current_html = _progress_html(0.0, "Loading model…")
        for line in proc.stdout:
            logf.write(line)
            logf.flush()
            stripped = line.rstrip()
            log_lines.append(stripped)

            if stripped.startswith("device="):
                phase_key = "setup"
                current_html = _progress_html(0.05, f"Loading model on {stripped.split('=', 1)[1]}…")
            elif stripped.startswith("setup_time="):
                phase_key = "generate"
                current_html = _progress_html(0.30, "Generating audio…")
            elif stripped.startswith("gen_time="):
                phase_key = "save"
                current_html = _progress_html(0.95, "Saving…")
            elif stripped.startswith("saved="):
                saved_paths.append(stripped.split("=", 1)[1])

            parsed = _parse_progress(stripped, phase_key)
            if parsed is not None:
                label, overall = parsed
                current_html = _progress_html(overall, label)

            yield (current_html, "\n".join(log_lines), *_no_change_audio_updates())
        proc.wait()

    if proc.returncode != 0:
        raise gr.Error(f"main.py exited with code {proc.returncode} — see {log_file}")

    if not saved_paths:
        raise gr.Error(f"No output produced; see {log_file}")
    missing = [p for p in saved_paths if not Path(p).exists()]
    if missing:
        raise gr.Error(f"Expected outputs missing: {missing}; see {log_file}")

    log_lines += ["", f"done: {len(saved_paths)} waveform(s) saved"]
    yield (_progress_html(1.0, "Done"), "\n".join(log_lines), *_final_audio_updates(saved_paths))


def _run_t2a(preset_name, prompt, negative_prompt, duration, steps, guidance, seed, num_waveforms):
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a prompt first")
    out_dir = _make_output_dir()
    cmd = [
        sys.executable, str(ROOT / "main.py"), "t2a",
        "--preset", preset_name,
        "--prompt", prompt,
        "--duration", str(float(duration)),
        "--steps", str(int(steps)),
        "--guidance", str(float(guidance)),
        "--seed", str(int(seed)),
        "--num-waveforms", str(int(num_waveforms)),
        "--output-dir", str(out_dir),
    ]
    if negative_prompt and negative_prompt.strip():
        cmd += ["--negative-prompt", negative_prompt]
    yield from _stream_subprocess(cmd, out_dir)


def _run_a2a(preset_name, source, prompt, negative_prompt, duration, steps, guidance, strength, seed, num_waveforms):
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a prompt first")
    if not source:
        raise gr.Error("Upload a source audio clip first")
    out_dir = _make_output_dir()
    # snapshot the source into the run dir preserving its extension (mp3, wav, …)
    ext = Path(source).suffix.lower() or ".wav"
    src_dst = out_dir / f"input{ext}"
    shutil.copy2(source, src_dst)
    cmd = [
        sys.executable, str(ROOT / "main.py"), "a2a",
        "--preset", preset_name,
        "--prompt", prompt,
        "--source", str(src_dst),
        "--duration", str(float(duration)),
        "--steps", str(int(steps)),
        "--guidance", str(float(guidance)),
        "--strength", str(float(strength)),
        "--seed", str(int(seed)),
        "--num-waveforms", str(int(num_waveforms)),
        "--output-dir", str(out_dir),
    ]
    if negative_prompt and negative_prompt.strip():
        cmd += ["--negative-prompt", negative_prompt]
    yield from _stream_subprocess(cmd, out_dir)


def _preset_caps(name: str) -> dict:
    p = get_preset(name)
    return {
        "supports_a2a": p.supports_a2a,
        "max_duration_s": p.max_duration_s,
        "default_steps": p.default_steps,
        "default_guidance": p.default_guidance,
        "sample_rate": p.sample_rate,
        "channels": p.channels,
        "description": p.description,
    }


def _on_preset_change(name: str):
    """Re-render slider bounds and the A2A-availability notice when the preset changes."""
    caps = _preset_caps(name)
    max_dur = float(caps["max_duration_s"])
    return (
        gr.update(maximum=max_dur, value=min(10.0, max_dur)),
        gr.update(value=int(caps["default_steps"])),
        gr.update(value=float(caps["default_guidance"])),
        f"**Sample rate:** {caps['sample_rate']} Hz · "
        f"**Channels:** {caps['channels']} · "
        f"**Audio-to-audio:** {'yes' if caps['supports_a2a'] else 'no'}  \n"
        f"{caps['description']}",
        gr.update(interactive=bool(caps["supports_a2a"])),
    )


def _audio_grid(prefix: str) -> list[gr.Audio]:
    """Stack of MAX_VARIATIONS audio components, all hidden until results land."""
    return [
        gr.Audio(
            label=f"Variation {i+1}",
            type="filepath",
            interactive=False,
            visible=False,
            elem_id=f"{prefix}_var_{i}",
        )
        for i in range(MAX_VARIATIONS)
    ]


def build_ui() -> gr.Blocks:
    presets = list_presets()
    default_preset = presets[0]
    default_caps = _preset_caps(default_preset)

    with gr.Blocks(title="iex0-audio") as ui:
        gr.Markdown(
            "# iex0-audio — text → audio · audio → audio\n"
            "Generate sound effects and ambience from text, or vary an existing clip. "
            "Output saved to `outputs/webui/<timestamp>/`."
        )
        with gr.Row():
            preset = gr.Dropdown(
                choices=presets, value=default_preset, label="Model preset",
                info="Switching presets re-renders the parameter ranges below.",
            )
        preset_info = gr.Markdown(
            f"**Sample rate:** {default_caps['sample_rate']} Hz · "
            f"**Channels:** {default_caps['channels']} · "
            f"**Audio-to-audio:** {'yes' if default_caps['supports_a2a'] else 'no'}  \n"
            f"{default_caps['description']}",
        )

        with gr.Tabs():
            with gr.Tab("Text → Audio"):
                with gr.Row():
                    with gr.Column(scale=1):
                        prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="footsteps on wet stone, reverberant cave",
                            lines=2,
                        )
                        neg = gr.Textbox(
                            label="Negative prompt", value="Low quality.", lines=1,
                        )
                        duration = gr.Slider(
                            minimum=1.0, maximum=float(default_caps["max_duration_s"]),
                            value=min(10.0, float(default_caps["max_duration_s"])),
                            step=0.5, label="Duration (s)",
                        )
                        steps = gr.Slider(
                            minimum=10, maximum=200, value=int(default_caps["default_steps"]),
                            step=5, label="Inference steps",
                        )
                        guidance = gr.Slider(
                            minimum=0.0, maximum=14.0, value=float(default_caps["default_guidance"]),
                            step=0.5, label="Guidance scale",
                        )
                        with gr.Row():
                            seed = gr.Number(value=0, precision=0, label="Seed")
                            num_waveforms = gr.Slider(
                                minimum=1, maximum=MAX_VARIATIONS, value=1, step=1,
                                label=f"Variations (1–{MAX_VARIATIONS})",
                            )
                        run_btn = gr.Button("Generate", variant="primary")
                    with gr.Column(scale=2):
                        progress_html = gr.HTML(value=_progress_html(0.0, "Idle"))
                        t2a_outs = _audio_grid("t2a")
                        with gr.Accordion("Debug log", open=False):
                            log = gr.Textbox(label="Raw subprocess output", lines=14, max_lines=30, autoscroll=True)

                run_btn.click(
                    _run_t2a,
                    inputs=[preset, prompt, neg, duration, steps, guidance, seed, num_waveforms],
                    outputs=[progress_html, log, *t2a_outs],
                )

            with gr.Tab("Audio → Audio"):
                gr.Markdown(
                    "Upload a source clip; the model will resynthesize variations guided by your prompt. "
                    "Disabled for presets that don't support audio conditioning."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        # gr.File with an explicit whitelist is the only reliable
                        # way to make macOS / browser file dialogs accept MP3 etc.
                        source = gr.File(
                            label="Source audio file",
                            file_count="single",
                            file_types=[".wav", ".mp3", ".flac", ".ogg", ".oga",
                                        ".m4a", ".aac", ".aiff", ".aif", ".opus"],
                            type="filepath",
                        )
                        source_preview = gr.Audio(
                            label="Source preview", interactive=False, type="filepath",
                        )
                        a2a_prompt = gr.Textbox(label="Prompt", lines=2,
                                                placeholder="same footsteps but on dry leaves")
                        a2a_neg = gr.Textbox(label="Negative prompt", value="Low quality.", lines=1)
                        a2a_duration = gr.Slider(
                            minimum=1.0, maximum=float(default_caps["max_duration_s"]),
                            value=min(10.0, float(default_caps["max_duration_s"])),
                            step=0.5, label="Duration (s)",
                        )
                        a2a_steps = gr.Slider(
                            minimum=10, maximum=200, value=int(default_caps["default_steps"]),
                            step=5, label="Inference steps",
                        )
                        a2a_guidance = gr.Slider(
                            minimum=0.0, maximum=14.0, value=float(default_caps["default_guidance"]),
                            step=0.5, label="Guidance scale",
                        )
                        strength = gr.Slider(
                            minimum=0.0, maximum=1.0, value=0.7, step=0.05,
                            label="Strength (0 = keep source · 1 = ignore source; engine-dependent)",
                        )
                        with gr.Row():
                            a2a_seed = gr.Number(value=0, precision=0, label="Seed")
                            a2a_num = gr.Slider(
                                minimum=1, maximum=MAX_VARIATIONS, value=1, step=1,
                                label=f"Variations (1–{MAX_VARIATIONS})",
                            )
                        a2a_run = gr.Button(
                            "Generate variation", variant="primary",
                            interactive=bool(default_caps["supports_a2a"]),
                        )
                    with gr.Column(scale=2):
                        a2a_progress = gr.HTML(value=_progress_html(0.0, "Idle"))
                        a2a_outs = _audio_grid("a2a")
                        with gr.Accordion("Debug log", open=False):
                            a2a_log = gr.Textbox(label="Raw subprocess output", lines=14, max_lines=30, autoscroll=True)

                a2a_run.click(
                    _run_a2a,
                    inputs=[preset, source, a2a_prompt, a2a_neg, a2a_duration,
                            a2a_steps, a2a_guidance, strength, a2a_seed, a2a_num],
                    outputs=[a2a_progress, a2a_log, *a2a_outs],
                )
                # Reflect the upload back into the inline player so users can
                # confirm the file decoded correctly before generating.
                source.change(lambda p: p, inputs=[source], outputs=[source_preview])

        preset.change(
            _on_preset_change,
            inputs=[preset],
            outputs=[duration, steps, guidance, preset_info, a2a_run],
        )

    return ui


if __name__ == "__main__":
    build_ui().launch(inbrowser=True)
