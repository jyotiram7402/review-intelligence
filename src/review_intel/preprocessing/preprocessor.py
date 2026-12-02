import logging
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from review_intel.config import PreprocessingSettings
from review_intel.interfaces import Transcriber
from review_intel.preprocessing.audio import load_audio
from review_intel.preprocessing.image import load_image
from review_intel.preprocessing.text import clean_text, split_sentences
from review_intel.schemas import ReviewInput

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PreparedReview:
    source: ReviewInput
    text: str = ""
    transcript: str | None = None
    waveform: np.ndarray | None = None
    image: Image.Image | None = None
    sentences: list[str] = field(default_factory=list)

    @property
    def review_id(self) -> str:
        return self.source.review_id

    @property
    def full_text(self) -> str:
        return " ".join(part for part in (self.text, self.transcript) if part)


class ReviewPreprocessor:
    def __init__(
        self,
        settings: PreprocessingSettings | None = None,
        transcriber: Transcriber | None = None,
    ) -> None:
        self._settings = settings or PreprocessingSettings()
        self._transcriber = transcriber

    def prepare(self, review: ReviewInput) -> PreparedReview:
        prepared = PreparedReview(source=review, text=clean_text(review.text))
        if review.audio_path:
            prepared.waveform = self._load_waveform(review)
            prepared.transcript = self._transcribe(prepared.waveform)
        if review.image_path:
            prepared.image = self._load_image(review)
        prepared.sentences = split_sentences(prepared.full_text)
        return prepared

    def _load_waveform(self, review: ReviewInput) -> np.ndarray | None:
        try:
            return load_audio(
                review.audio_path,
                sample_rate=self._settings.sample_rate,
                max_seconds=self._settings.max_audio_seconds,
            )
        except Exception as exc:
            logger.warning("Skipping audio for review %s: %s", review.review_id, exc)
            return None

    def _transcribe(self, waveform: np.ndarray | None) -> str | None:
        if self._transcriber is None or waveform is None or waveform.size == 0:
            return None
        transcript = clean_text(self._transcriber.transcribe(waveform, self._settings.sample_rate))
        return transcript or None

    def _load_image(self, review: ReviewInput) -> Image.Image | None:
        try:
            return load_image(review.image_path, max_side=self._settings.max_image_side)
        except Exception as exc:
            logger.warning("Skipping image for review %s: %s", review.review_id, exc)
            return None
