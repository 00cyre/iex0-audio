from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class GenerationResult:
    """One generated waveform plus the format needed to write it."""
    waveform: np.ndarray  # shape (channels, samples), float32 in [-1, 1]
    sample_rate: int
    seed_used: int


class AudioEngine(ABC):
    """Common contract every audio model adapter implements.

    Subclasses set the class-level capability fields, then implement load(),
    text_to_audio(), and (optionally) audio_to_audio(). The CLI and webui only
    depend on this interface — new models are one new subclass plus a
    presets.py entry.
    """

    name: str = "abstract"
    sample_rate: int = 44100
    channels: int = 2
    max_duration_s: float = 10.0
    supports_a2a: bool = False
    default_steps: int = 100
    default_guidance: float = 7.0

    def __init__(self, repo: str, **kwargs):
        self.repo = repo
        self.kwargs = kwargs
        self.device: str | None = None

    @abstractmethod
    def load(self, device: str) -> None:
        """Download (if needed) and move the model to `device`."""

    @abstractmethod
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
        ...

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
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement audio-to-audio"
        )
