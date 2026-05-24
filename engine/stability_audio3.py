"""Stable Audio 3 Medium adapter.

The `stable_audio_3` package is **not on PyPI** — it ships from
`https://github.com/Stability-AI/stable-audio-3`. Install with:

    just sync-sa3

If the package isn't installed, importing this module fails at load-time with
a clear message; the rest of iex0-audio keeps working without it.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from engine.base import AudioEngine, GenerationResult


def _require_stable_audio_3():
    try:
        from stable_audio_3 import StableAudioModel  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "stable_audio_3 is not installed. Run `just sync-sa3` "
            "(or `uv pip install --no-deps git+https://github.com/Stability-AI/stable-audio-3.git`) "
            "to fetch it from GitHub."
        ) from e


class StabilityAudio3(AudioEngine):
    """Wraps Stability's standalone `stable_audio_3` package.

    Supports both init-audio variation (preserve overall structure, add new
    detail via `init_audio` + `init_noise_level`) and inpainting (regenerate a
    specific window via `inpaint_audio` + `inpaint_mask_*_seconds`). v1 uses
    init-audio mode for audio-to-audio since the user's stated goal is
    "variations of the same audio".
    """

    name = "stable-audio-3-medium"
    sample_rate = 44100  # confirmed at load() time from model config
    channels = 2
    max_duration_s = 240.0
    supports_a2a = True
    default_steps = 8       # SA3 README touts 8-step generation
    default_guidance = 1.0  # SA3 default cfg_scale

    def __init__(self, variant: str = "medium", **kwargs):
        super().__init__(repo=f"stable-audio-3-{variant}", **kwargs)
        self.variant = variant
        self.model = None

    def load(self, device: str) -> None:
        _require_stable_audio_3()
        from stable_audio_3 import StableAudioModel

        # SA3 takes device + model_half directly in from_pretrained.
        # model_half=True → fp16 on supported devices.
        self.model = StableAudioModel.from_pretrained(
            self.variant,
            device=device,
            model_half=(device in ("mps", "cuda")),
        )
        # Refresh sample_rate from model config if exposed
        cfg = getattr(self.model, "model_config", None) or getattr(self.model, "config", None)
        if cfg is not None:
            sr = getattr(cfg, "sample_rate", None) or (
                cfg.get("sample_rate") if isinstance(cfg, dict) else None
            )
            if isinstance(sr, int) and sr > 0:
                self.sample_rate = sr
        self.device = device

    def _to_results(self, audio: torch.Tensor, base_seed: int) -> list[GenerationResult]:
        # generate() returns torch.Tensor — shape (batch, channels, samples) when
        # batch_size>1, else (channels, samples).
        t = audio if isinstance(audio, torch.Tensor) else torch.as_tensor(audio)
        if t.ndim == 2:
            t = t.unsqueeze(0)
        results = []
        for i in range(t.shape[0]):
            wav = t[i].detach().float().cpu().numpy().astype(np.float32)
            results.append(GenerationResult(
                waveform=wav,
                sample_rate=self.sample_rate,
                seed_used=base_seed + i,
            ))
        return results

    def text_to_audio(
        self,
        prompt: str,
        *,
        negative_prompt: str | None,
        duration_s: float,
        steps: int,
        guidance: float,
        seed: int,
        num_waveforms: int,
    ) -> list[GenerationResult]:
        assert self.model is not None, "call load() first"
        audio = self.model.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            duration=float(duration_s),
            steps=int(steps),
            cfg_scale=float(guidance),
            batch_size=int(num_waveforms),
            seed=int(seed),
        )
        return self._to_results(audio, seed)

    def audio_to_audio(
        self,
        prompt: str,
        source_path: str,
        *,
        negative_prompt: str | None,
        duration_s: float,
        steps: int,
        guidance: float,
        strength: float,
        seed: int,
        num_waveforms: int,
    ) -> list[GenerationResult]:
        from engine.audio_io import load_audio

        assert self.model is not None, "call load() first"
        wav, sr = load_audio(source_path)  # (channels, samples) float32
        init_tensor = torch.from_numpy(wav)
        # SA3 expects init_audio as (sample_rate, tensor) — note the order
        init_audio = (int(sr), init_tensor)
        audio = self.model.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            duration=float(duration_s),
            steps=int(steps),
            cfg_scale=float(guidance),
            batch_size=int(num_waveforms),
            seed=int(seed),
            init_audio=init_audio,
            init_noise_level=float(strength),
        )
        return self._to_results(audio, seed)
