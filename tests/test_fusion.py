import numpy as np
import pytest
import torch

from review_intel.config import FusionSettings
from review_intel.features.extractor import ModalityFeatures
from review_intel.fusion.consistency import CrossModalConsistencyChecker
from review_intel.fusion.fusion import FusionLayout, MultimodalFusion
from review_intel.fusion.network import (
    AUTHENTICITY_CLASSES,
    AuthenticityHead,
    GatedFusionClassifier,
    save_classifier,
)

LAYOUT = FusionLayout(text_dim=4, audio_dim=3, image_dim=2)


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_fusion_vector_layout_and_mask():
    features = ModalityFeatures(transcript=unit(1, 0, 0, 0), image=unit(0, 1))
    fused = MultimodalFusion(LAYOUT).fuse(features)

    assert fused.vector.shape == (LAYOUT.size,)
    assert np.array_equal(fused.mask, [1.0, 0.0, 1.0])
    assert np.array_equal(fused.vector[:4], [1.0, 0.0, 0.0, 0.0])
    assert np.array_equal(fused.vector[4:7], [0.0, 0.0, 0.0])
    assert np.array_equal(fused.vector[-3:], [1.0, 0.0, 1.0])


def test_fusion_rejects_wrong_dimension():
    with pytest.raises(ValueError):
        MultimodalFusion(LAYOUT).fuse(ModalityFeatures(text=np.ones(5, dtype=np.float32)))


def test_consistency_detects_mismatched_voice():
    checker = CrossModalConsistencyChecker(FusionSettings())
    aligned = checker.evaluate(ModalityFeatures(text=unit(1, 1), transcript=unit(1, 1)))
    conflicting = checker.evaluate(ModalityFeatures(text=unit(1, 0), transcript=unit(0, 1)))

    assert aligned.score == 1.0 and aligned.consistent
    assert conflicting.score == 0.0 and not conflicting.consistent


def test_consistency_defaults_to_trusted_for_single_modality():
    report = CrossModalConsistencyChecker().evaluate(ModalityFeatures(text=unit(1, 0)))
    assert report.score == 1.0
    assert report.text_audio is None and report.text_image is None


def test_gated_classifier_handles_missing_modalities():
    model = GatedFusionClassifier(LAYOUT, hidden_dim=8).eval()
    batch = torch.zeros(2, LAYOUT.size)
    batch[0, :4] = 1.0
    batch[0, -3] = 1.0
    logits = model(batch)
    assert logits.shape == (2, len(AUTHENTICITY_CLASSES))
    assert torch.isfinite(logits).all()


def test_authenticity_head_round_trip(tmp_path):
    model = GatedFusionClassifier(LAYOUT, hidden_dim=8)
    path = save_classifier(model, tmp_path / "head.pt")
    head = AuthenticityHead.from_checkpoint(path)

    probabilities = head.predict_proba(np.zeros(LAYOUT.size, dtype=np.float32))
    assert head.layout == LAYOUT
    assert probabilities.shape == (1, 3)
    assert np.isclose(probabilities.sum(), 1.0)
