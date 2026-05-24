from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from engine.base import AudioEngine, GenerationResult


class DiffusersStableAudio(AudioEngine):
    """Wraps diffusers.StableAudioPipeline (stabilityai/stable-audio-open-1.0).

    Native audio-to-audio via the `initial_audio_waveforms` kwarg.
    Stereo 44.1 kHz, up to ~47 seconds per clip.
    """

    name = "stable-audio-open-1.0"
    sample_rate = 44100
    channels = 2
    max_duration_s = 47.0
    supports_a2a = True
    default_steps = 100
    default_guidance = 7.0

    def __init__(self, repo: str = "stabilityai/stable-audio-open-1.0", **kwargs):
        super().__init__(repo, **kwargs)
        self.pipe = None

    def load(self, device: str) -> None:
        from diffusers import StableAudioPipeline

        dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
        self.pipe = StableAudioPipeline.from_pretrained(self.repo, torch_dtype=dtype)
        self.pipe = self.pipe.to(device)
        # Cache the default (stochastic) scheduler — used for text-to-audio.
        # Audio-to-audio swaps to a deterministic scheduler at call time, see below.
        self._default_scheduler = self.pipe.scheduler
        # honour the configured rate if the pipeline reports one
        sr = getattr(getattr(self.pipe, "vae", None), "sampling_rate", None)
        if isinstance(sr, int) and sr > 0:
            self.sample_rate = sr
        self.device = device

    def _generator(self, seed: int) -> torch.Generator:
        # MPS generators are flaky for some ops — keep generator on CPU.
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        return gen

    def _waveforms_to_results(self, audios: torch.Tensor, seed: int) -> list[GenerationResult]:
        # diffusers returns shape (batch, channels, samples), float in [-1, 1]
        results = []
        for i in range(audios.shape[0]):
            wav = audios[i].T.float().cpu().numpy()  # → (samples, channels)
            wav = wav.T  # back to (channels, samples) for our convention
            results.append(GenerationResult(waveform=wav, sample_rate=self.sample_rate, seed_used=seed + i))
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
        assert self.pipe is not None, "call load() first"
        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or "Low quality.",
            num_inference_steps=int(steps),
            audio_end_in_s=float(duration_s),
            guidance_scale=float(guidance),
            num_waveforms_per_prompt=int(num_waveforms),
            generator=self._generator(seed),
        )
        return self._waveforms_to_results(result.audios, seed)

    def audio_to_audio(
        self,
        prompt: str,
        source_path: str,
        *,
        negative_prompt: str | None,
        duration_s: float,
        steps: int,
        guidance: float,
        strength: float,  # noqa: ARG002 — Stable Audio Open doesn't expose strength directly
        seed: int,
        num_waveforms: int,
    ) -> list[GenerationResult]:
        from engine.audio_io import load_audio

        assert self.pipe is not None, "call load() first"
        wav, sr = load_audio(source_path)  # (channels, samples) float32
        # pipeline expects (batch, channels, samples); promote mono → stereo if needed
        if wav.shape[0] == 1:
            wav = np.repeat(wav, 2, axis=0)
        # Match the pipeline's dtype AND device so the VAE encoder doesn't error
        # on dtype or device mismatches against the weights.
        pipe_dtype = getattr(self.pipe, "dtype", None) or torch.float16
        target_device = self.device or "cpu"
        init_audio = torch.from_numpy(wav).unsqueeze(0).to(device=target_device, dtype=pipe_dtype)
        # CosineDPMSolverMultistepScheduler uses a stochastic Brownian-tree noise
        # sampler that's initialized at t=0; in A2A we start at t>0, which makes
        # the tree recurse infinitely when queried. Swap to a deterministic ODE
        # scheduler for the A2A call, then restore.
        from diffusers import DPMSolverMultistepScheduler
        prev_scheduler = self.pipe.scheduler
        try:
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(prev_scheduler.config)
            result = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or "Low quality.",
                num_inference_steps=int(steps),
                audio_end_in_s=float(duration_s),
                guidance_scale=float(guidance),
                num_waveforms_per_prompt=int(num_waveforms),
                generator=self._generator(seed),
                initial_audio_waveforms=init_audio,
                initial_audio_sampling_rate=int(sr),
            )
        finally:
            self.pipe.scheduler = prev_scheduler
        return self._waveforms_to_results(result.audios, seed)
