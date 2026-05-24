"""Audio input loading that handles WAV, MP3, FLAC, OGG, M4A, etc.

soundfile / libsndfile MP3 support is wheel-dependent on macOS — older wheels
silently fail on MP3 with a confusing "unsupported format" error. librosa
backs onto audioread (ffmpeg/avconv) for anything libsndfile can't handle, so
we try soundfile first for speed and fall back to librosa for breadth.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


SUPPORTED_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".oga", ".m4a", ".aac", ".aiff", ".aif", ".opus"}


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Load any common audio file as (channels, samples) float32 in [-1, 1], plus sample rate.

    Mono files come back as shape (1, N); stereo as (2, N). Higher channel
    counts are preserved as (C, N).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"audio not found: {path}")

    # Try soundfile first — fast, no subprocess, handles WAV/FLAC/OGG and
    # increasingly MP3 with recent libsndfile.
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
        # soundfile returns (samples, channels); transpose to (channels, samples)
        return np.ascontiguousarray(data.T), int(sr)
    except Exception:
        # Fall through to librosa for MP3/M4A/AAC when libsndfile can't help.
        pass

    import librosa

    # librosa default is mono; ask for native channels with mono=False.
    data, sr = librosa.load(str(path), sr=None, mono=False)
    if data.ndim == 1:
        data = data[None, :]
    return data.astype(np.float32, copy=False), int(sr)
