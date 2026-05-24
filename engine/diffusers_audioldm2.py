from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from engine.base import AudioEngine, GenerationResult


class DiffusersAudioLDM2(AudioEngine):
    """Wraps diffusers.AudioLDM2Pipeline (cvssp/audioldm2, -large, -music).

    Mono 16 kHz output. Audio-to-audio is approximate — we VAE-encode the source
    spectrogram and inject it as `latents` after partial re-noising, since the
    pipeline has no first-class `initial_audio_waveforms` parameter.
    """

    name = "audioldm2"
    sample_rate = 16000
    channels = 1
    max_duration_s = 30.0
    supports_a2a = False  # disabled by default until verified end-to-end
    default_steps = 200
    default_guidance = 3.5

    def __init__(self, repo: str = "cvssp/audioldm2", **kwargs):
        super().__init__(repo, **kwargs)
        self.pipe = None

    def load(self, device: str) -> None:
        from diffusers import AudioLDM2Pipeline

        dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
        self.pipe = AudioLDM2Pipeline.from_pretrained(self.repo, torch_dtype=dtype)
        self.pipe = self.pipe.to(device)
        self.device = device

    def _generator(self, seed: int) -> torch.Generator:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        return gen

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
            audio_length_in_s=float(duration_s),
            guidance_scale=float(guidance),
            num_waveforms_per_prompt=int(num_waveforms),
            generator=self._generator(seed),
        )
        # AudioLDM2 returns shape (batch, samples) at 16 kHz mono
        audios = np.asarray(result.audios)
        if audios.ndim == 2:
            audios = audios[:, None, :]  # → (batch, 1, samples)
        results = []
        for i in range(audios.shape[0]):
            results.append(GenerationResult(
                waveform=audios[i].astype(np.float32),
                sample_rate=self.sample_rate,
                seed_used=seed + i,
            ))
        return results
