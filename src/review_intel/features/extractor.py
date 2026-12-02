from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from review_intel.interfaces import AudioEncoder, TextEncoder, VisionLanguageEncoder
from review_intel.preprocessing.preprocessor import PreparedReview

DEFAULT_IMAGE_CAPTION = "a photo of a product"


@dataclass(slots=True)
class ModalityFeatures:
    text: np.ndarray | None = None
    transcript: np.ndarray | None = None
    audio: np.ndarray | None = None
    image: np.ndarray | None = None
    caption: np.ndarray | None = None

    @property
    def language(self) -> np.ndarray | None:
        return self.text if self.text is not None else self.transcript


class FeatureExtractor:
    def __init__(
        self,
        text_encoder: TextEncoder,
        audio_encoder: AudioEncoder | None = None,
        vision_encoder: VisionLanguageEncoder | None = None,
        sample_rate: int = 16_000,
    ) -> None:
        self._text_encoder = text_encoder
        self._audio_encoder = audio_encoder
        self._vision_encoder = vision_encoder
        self._sample_rate = sample_rate

    @property
    def text_dimension(self) -> int:
        return self._text_encoder.dimension

    @property
    def audio_dimension(self) -> int | None:
        return self._audio_encoder.dimension if self._audio_encoder else None

    @property
    def image_dimension(self) -> int | None:
        return self._vision_encoder.dimension if self._vision_encoder else None

    def extract(self, reviews: Sequence[PreparedReview]) -> list[ModalityFeatures]:
        features = [ModalityFeatures() for _ in reviews]
        self._encode_language(reviews, features, "text", lambda review: review.text)
        self._encode_language(reviews, features, "transcript", lambda review: review.transcript)
        self._encode_audio(reviews, features)
        self._encode_images(reviews, features)
        return features

    def _encode_language(
        self,
        reviews: Sequence[PreparedReview],
        features: list[ModalityFeatures],
        attribute: str,
        selector: Callable[[PreparedReview], str | None],
    ) -> None:
        indices = [index for index, review in enumerate(reviews) if selector(review)]
        if not indices:
            return
        embeddings = self._text_encoder.encode([selector(reviews[index]) for index in indices])
        for row, index in enumerate(indices):
            setattr(features[index], attribute, embeddings[row])

    def _encode_audio(
        self, reviews: Sequence[PreparedReview], features: list[ModalityFeatures]
    ) -> None:
        if self._audio_encoder is None:
            return
        for review, feature in zip(reviews, features, strict=True):
            if review.waveform is not None and review.waveform.size:
                feature.audio = self._audio_encoder.encode(review.waveform, self._sample_rate)

    def _encode_images(
        self, reviews: Sequence[PreparedReview], features: list[ModalityFeatures]
    ) -> None:
        if self._vision_encoder is None:
            return
        indices = [index for index, review in enumerate(reviews) if review.image is not None]
        if not indices:
            return
        images = self._vision_encoder.encode_images([reviews[index].image for index in indices])
        captions = self._vision_encoder.encode_texts(
            [reviews[index].full_text or DEFAULT_IMAGE_CAPTION for index in indices]
        )
        for row, index in enumerate(indices):
            features[index].image = images[row]
            features[index].caption = captions[row]
