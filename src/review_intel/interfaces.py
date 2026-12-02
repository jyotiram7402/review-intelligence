from collections.abc import Sequence
from typing import Protocol

import numpy as np
from PIL import Image

from review_intel.schemas import SentimentScore


class TextEncoder(Protocol):
    @property
    def dimension(self) -> int: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class Transcriber(Protocol):
    def transcribe(self, waveform: np.ndarray, sample_rate: int) -> str: ...


class AudioEncoder(Protocol):
    @property
    def dimension(self) -> int: ...

    def encode(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray: ...


class VisionLanguageEncoder(Protocol):
    @property
    def dimension(self) -> int: ...

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray: ...

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray: ...


class SentimentModel(Protocol):
    def predict(self, texts: Sequence[str]) -> list[SentimentScore]: ...


class AspectPolarityModel(Protocol):
    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[SentimentScore]: ...


class AIDetectorModel(Protocol):
    def predict(self, texts: Sequence[str]) -> list[float]: ...


class TextGenerator(Protocol):
    def generate(self, prompt: str) -> str: ...
