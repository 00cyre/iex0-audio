"""CLI entrypoint — invoked as a subprocess by webui.py so each run is isolated.

Emits landmark lines on stdout so the UI can parse phase + progress:
    model=...        the loaded preset
    device=...       mps / cuda / cpu
    setup_time=...   seconds spent loading
    gen_time=...     seconds spent generating
    saved=<path>     final wav location (one per waveform)
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from engine import GenerationResult, get_preset, list_presets, pick_device


def _save(result: GenerationResult, path: Path) -> None:
    # soundfile expects (samples, channels)
    wav = result.waveform.T.astype(np.float32)
    sf.write(str(path), wav, result.sample_rate, subtype="PCM_16")


def _write_meta(out_dir: Path, payload: dict) -> None:
    (out_dir / "meta.json").write_text(json.dumps(payload, indent=2))


def _common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", required=True, choices=list_presets())
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative-prompt", default=None)
    p.add_argument("--duration", type=float, default=10.0)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--guidance", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-waveforms", type=int, default=1)
    p.add_argument("--output-dir", required=True)


def _resolve_defaults(args: argparse.Namespace, preset) -> None:
    if args.steps is None:
        args.steps = preset.default_steps
    if args.guidance is None:
        args.guidance = preset.default_guidance


def run_text_to_audio(args: argparse.Namespace) -> int:
    preset = get_preset(args.preset)
    _resolve_defaults(args, preset)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = pick_device()
    print(f"model={args.preset}", flush=True)
    print(f"device={device}", flush=True)

    t0 = time.time()
    engine = preset.factory()
    engine.load(device)
    setup_time = time.time() - t0
    print(f"setup_time={setup_time:.2f}", flush=True)

    t1 = time.time()
    results = engine.text_to_audio(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        duration_s=args.duration,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
        num_waveforms=args.num_waveforms,
    )
    gen_time = time.time() - t1
    print(f"gen_time={gen_time:.2f}", flush=True)

    saved_paths: list[str] = []
    for i, r in enumerate(results):
        path = out_dir / ("output.wav" if i == 0 else f"output_{i}.wav")
        _save(r, path)
        print(f"saved={path}", flush=True)
        saved_paths.append(str(path))

    _write_meta(out_dir, {
        "mode": "text-to-audio",
        "preset": args.preset,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "duration_s": args.duration,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "num_waveforms": args.num_waveforms,
        "device": device,
        "sample_rate": engine.sample_rate,
        "channels": engine.channels,
        "setup_time_s": setup_time,
        "gen_time_s": gen_time,
        "outputs": saved_paths,
    })
    return 0


def run_audio_to_audio(args: argparse.Namespace) -> int:
    preset = get_preset(args.preset)
    if not preset.supports_a2a:
        print(f"error: preset {args.preset} does not support audio-to-audio", file=sys.stderr, flush=True)
        return 2
    _resolve_defaults(args, preset)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = pick_device()
    print(f"model={args.preset}", flush=True)
    print(f"device={device}", flush=True)

    t0 = time.time()
    engine = preset.factory()
    engine.load(device)
    setup_time = time.time() - t0
    print(f"setup_time={setup_time:.2f}", flush=True)

    t1 = time.time()
    results = engine.audio_to_audio(
        prompt=args.prompt,
        source_path=args.source,
        negative_prompt=args.negative_prompt,
        duration_s=args.duration,
        steps=args.steps,
        guidance=args.guidance,
        strength=args.strength,
        seed=args.seed,
        num_waveforms=args.num_waveforms,
    )
    gen_time = time.time() - t1
    print(f"gen_time={gen_time:.2f}", flush=True)

    saved_paths: list[str] = []
    for i, r in enumerate(results):
        path = out_dir / ("output.wav" if i == 0 else f"output_{i}.wav")
        _save(r, path)
        print(f"saved={path}", flush=True)
        saved_paths.append(str(path))

    _write_meta(out_dir, {
        "mode": "audio-to-audio",
        "preset": args.preset,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "source": args.source,
        "duration_s": args.duration,
        "steps": args.steps,
        "guidance": args.guidance,
        "strength": args.strength,
        "seed": args.seed,
        "num_waveforms": args.num_waveforms,
        "device": device,
        "sample_rate": engine.sample_rate,
        "channels": engine.channels,
        "setup_time_s": setup_time,
        "gen_time_s": gen_time,
        "outputs": saved_paths,
    })
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="iex0-audio CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    t2a = sub.add_parser("t2a", help="text-to-audio")
    _common_args(t2a)

    a2a = sub.add_parser("a2a", help="audio-to-audio")
    _common_args(a2a)
    a2a.add_argument("--source", required=True, help="path to source .wav")
    a2a.add_argument("--strength", type=float, default=0.7,
                     help="0=keep source, 1=ignore source (engine-dependent)")

    args = parser.parse_args(argv)
    if args.cmd == "t2a":
        return run_text_to_audio(args)
    if args.cmd == "a2a":
        return run_audio_to_audio(args)
    parser.error(f"unknown command {args.cmd!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
