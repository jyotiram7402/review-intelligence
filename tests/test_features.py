import numpy as np
from PIL import Image

from review_intel.features.extractor import FeatureExtractor
from review_intel.features.text_encoder import HashingTextEncoder
from review_intel.preprocessing.preprocessor import PreparedReview
from review_intel.schemas import ReviewInput


class StubAudioEncoder:
    dimension = 4

    def encode(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        return np.ones(self.dimension, dtype=np.float32)


class StubVisionEncoder:
    dimension = 3

    def encode_images(self, images):
        return np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(images), 1))

    def encode_texts(self, texts):
        return np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(texts), 1))


def test_hashing_encoder_returns_unit_vectors():
    encoder = HashingTextEncoder(dimension=256)
    matrix = encoder.encode(["good battery life", "late delivery"])
    assert matrix.shape == (2, 256)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)
    assert encoder.encode([]).shape == (0, 256)


def test_hashing_encoder_scores_duplicates_higher():
    encoder = HashingTextEncoder(dimension=512)
    first, duplicate, other = encoder.encode(
        ["Amazing watch, buy it today", "Amazing watch, buy it today!", "Strap broke in a week"]
    )
    assert float(first @ duplicate) > float(first @ other)


def test_extractor_handles_mixed_modalities():
    multimodal = PreparedReview(
        source=ReviewInput(review_id="r1", text="Great watch"),
        text="Great watch",
        transcript="It works",
        waveform=np.zeros(10, dtype=np.float32),
        image=Image.new("RGB", (8, 8)),
    )
    text_only = PreparedReview(source=ReviewInput(review_id="r2", text="Bad"), text="Bad")

    extractor = FeatureExtractor(HashingTextEncoder(64), StubAudioEncoder(), StubVisionEncoder())
    first, second = extractor.extract([multimodal, text_only])

    assert first.text.shape == (64,)
    assert first.transcript.shape == (64,)
    assert first.audio.shape == (4,)
    assert np.array_equal(first.image, [1.0, 0.0, 0.0])
    assert np.array_equal(first.caption, [0.0, 1.0, 0.0])
    assert second.audio is None and second.image is None and second.transcript is None
    assert second.language is second.text
    assert extractor.audio_dimension == 4
    assert extractor.image_dimension == 3
