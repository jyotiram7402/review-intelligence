from pathlib import Path

import librosa
import numpy as np


def normalize_waveform(waveform: np.ndarray) -> np.ndarray:
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.size == 0:
        return waveform
    centered = waveform - waveform.mean()
    peak = float(np.abs(centered).max())
    return centered / peak if peak > 0 else centered


def load_audio(
    path: str | Path,
    sample_rate: int = 16_000,
    max_seconds: float | None = 120.0,
    top_db: float = 30.0,
) -> np.ndarray:
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    waveform, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True, duration=max_seconds)
    if waveform.size:
        waveform, _ = librosa.effects.trim(waveform, top_db=top_db)
    return normalize_waveform(waveform)
