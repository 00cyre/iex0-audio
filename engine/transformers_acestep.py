"""ACE-Step 1.5 adapter — music generation via the transformers text-to-audio pipeline.

The model card and README are code-light; we use the `pipeline("text-to-audio", ...)`
entrypoint which the model card itself documents. Audio-conditioned modes
(refer-audio / cover / repaint / vocal-to-BGM) are not wired up in v1 — the
upstream API for them isn't published yet. Treat this preset as experimental:
`trust_remote_code` runs custom code that may have CUDA-leaning kernels.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from engine.base import AudioEngine, GenerationResult


class TransformersAceStep(AudioEngine):
    """Wraps ACE-Step/Ace-Step1.5 via transformers text-to-audio pipeline.

    Music-focused — produces full songs/loops, not SFX. License is MIT
    (commercial-friendly). MPS support is not documented upstream; expect
    fallback warnings.
    """

    name = "ace-step-1.5"
    sample_rate = 48000  # refreshed at load() time from pipeline.sampling_rate
    channels = 2
    max_duration_s = 240.0
    supports_a2a = False
    default_steps = 50
    default_guidance = 7.0

    def __init__(self, repo: str = "ACE-Step/Ace-Step1.5", **kwargs):
        super().__init__(repo, **kwargs)
        self.pipe = None

    def load(self, device: str) -> None:
        from transformers import pipeline

        dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
        # device arg: transformers wants -1 for CPU, an int for cuda index, or the string "mps"
        device_arg = device if device == "mps" else (0 if device == "cuda" else -1)
        self.pipe = pipeline(
            "text-to-audio",
            model=self.repo,
            trust_remote_code=True,
            torch_dtype=dtype,
            device=device_arg,
        )
        # Refresh sample_rate from the loaded pipeline if exposed
        sr = getattr(self.pipe, "sampling_rate", None)
        if sr is None:
            sr = getattr(getattr(self.pipe, "model", None), "config", None)
            sr = getattr(sr, "sampling_rate", None) if sr is not None else None
        if isinstance(sr, int) and sr > 0:
            self.sample_rate = sr
        self.device = device

    def text_to_audio(
        self,
        prompt: str,
        *,
        negative_prompt: str | None,  # noqa: ARG002 — not surfaced by the text-to-audio pipeline
        duration_s: float,  # noqa: ARG002 — controlled by max_new_tokens or model defaults
        steps: int,  # noqa: ARG002
        guidance: float,  # noqa: ARG002
        seed: int,
        num_waveforms: int,
    ) -> list[GenerationResult]:
        assert self.pipe is not None, "call load() first"
        all_results: list[GenerationResult] = []
        for i in range(int(num_waveforms)):
            torch.manual_seed(int(seed) + i)
            out = self.pipe(prompt)
            audio = out.get("audio") if isinstance(out, dict) else out
            sr = out.get("sampling_rate", self.sample_rate) if isinstance(out, dict) else self.sample_rate
            arr = np.asarray(audio, dtype=np.float32)
            # Normalise shape to (channels, samples)
            if arr.ndim == 1:
                arr = arr[None, :]
            elif arr.ndim == 3:
                arr = arr[0]
            elif arr.ndim == 2 and arr.shape[0] > arr.shape[1]:
                # likely (samples, channels) — transpose
                arr = arr.T
            all_results.append(GenerationResult(
                waveform=arr,
                sample_rate=int(sr),
                seed_used=int(seed) + i,
            ))
        return all_results
