from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from engine.base import AudioEngine


@dataclass
class Preset:
    name: str
    description: str
    factory: Callable[[], AudioEngine]
    hf_repo: str  # canonical Hugging Face repo id — used by the pre-flight access check
    # Capability hints duplicated here so the UI can populate sliders before loading the model.
    sample_rate: int
    channels: int
    max_duration_s: float
    supports_a2a: bool
    default_steps: int
    default_guidance: float
    gated: bool = False  # repo requires explicit access grant from the model owner


def _stable_audio_open() -> AudioEngine:
    from engine.diffusers_stable_audio import DiffusersStableAudio
    return DiffusersStableAudio()


def _audioldm2(repo: str):
    def factory() -> AudioEngine:
        from engine.diffusers_audioldm2 import DiffusersAudioLDM2
        return DiffusersAudioLDM2(repo=repo)
    return factory


def _stability_audio3(variant: str):
    def factory() -> AudioEngine:
        from engine.stability_audio3 import StabilityAudio3
        return StabilityAudio3(variant=variant)
    return factory


def _acestep() -> AudioEngine:
    from engine.transformers_acestep import TransformersAceStep
    return TransformersAceStep()


PRESETS: dict[str, Preset] = {
    "stable-audio-open-1.0": Preset(
        name="stable-audio-open-1.0",
        description="Stability AI · stereo 44.1 kHz · ≤47 s · native audio-to-audio · best default for SFX/ambience",
        factory=_stable_audio_open,
        hf_repo="stabilityai/stable-audio-open-1.0",
        gated=True,
        sample_rate=44100,
        channels=2,
        max_duration_s=47.0,
        supports_a2a=True,
        default_steps=100,
        default_guidance=7.0,
    ),
    "audioldm2": Preset(
        name="audioldm2",
        description="CVSSP · mono 16 kHz · ~30 s · text-to-audio (no A2A yet) · alternative timbre for variety",
        factory=_audioldm2("cvssp/audioldm2"),
        hf_repo="cvssp/audioldm2",
        sample_rate=16000,
        channels=1,
        max_duration_s=30.0,
        supports_a2a=False,
        default_steps=200,
        default_guidance=3.5,
    ),
    "audioldm2-large": Preset(
        name="audioldm2-large",
        description="CVSSP · mono 16 kHz · ~30 s · 1.5 B param variant — slower, higher fidelity",
        factory=_audioldm2("cvssp/audioldm2-large"),
        hf_repo="cvssp/audioldm2-large",
        sample_rate=16000,
        channels=1,
        max_duration_s=30.0,
        supports_a2a=False,
        default_steps=200,
        default_guidance=3.5,
    ),
    "audioldm2-music": Preset(
        name="audioldm2-music",
        description="CVSSP · mono 16 kHz · ~30 s · music-trained checkpoint",
        factory=_audioldm2("cvssp/audioldm2-music"),
        hf_repo="cvssp/audioldm2-music",
        sample_rate=16000,
        channels=1,
        max_duration_s=30.0,
        supports_a2a=False,
        default_steps=200,
        default_guidance=3.5,
    ),
    "stable-audio-3-medium": Preset(
        name="stable-audio-3-medium",
        description="Stability AI · 2B params · stereo · 8-step fast generation · init-audio variations · requires `just sync-sa3`",
        factory=_stability_audio3("medium"),
        hf_repo="stabilityai/stable-audio-3-medium",
        gated=True,
        sample_rate=44100,
        channels=2,
        max_duration_s=240.0,
        supports_a2a=True,
        default_steps=8,
        default_guidance=1.0,
    ),
    "stable-audio-3-small-sfx-base": Preset(
        name="stable-audio-3-small-sfx-base",
        description="Stability AI · 0.6B params · SFX-tuned · fastest SA3 variant · ideal for game sound effects · requires `just sync-sa3`",
        factory=_stability_audio3("small-sfx-base"),
        hf_repo="stabilityai/stable-audio-3-small-sfx-base",
        gated=True,
        sample_rate=44100,
        channels=2,
        max_duration_s=60.0,
        supports_a2a=True,
        default_steps=50,
        default_guidance=7.0,
    ),
    "ace-step-1.5": Preset(
        name="ace-step-1.5",
        description="ACE-Step · music/songs · MIT license · trust_remote_code=True · experimental on MPS",
        factory=_acestep,
        hf_repo="ACE-Step/Ace-Step1.5",
        sample_rate=48000,
        channels=2,
        max_duration_s=240.0,
        supports_a2a=False,
        default_steps=50,
        default_guidance=7.0,
    ),
}


def list_presets() -> list[str]:
    return list(PRESETS.keys())


def get_preset(name: str) -> Preset:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; available: {', '.join(PRESETS)}")
    return PRESETS[name]
