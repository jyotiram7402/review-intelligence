import numpy as np
import pytest
from pydantic import ValidationError

from review_intel.config import Settings, load_settings
from review_intel.schemas import ReviewInput
from review_intel.utils import clamp, compile_terms, cosine_similarity, normalize_rows, ramp


def test_review_requires_some_content():
    with pytest.raises(ValidationError):
        ReviewInput(review_id="r1", text="   ")


def test_review_rating_bounds():
    with pytest.raises(ValidationError):
        ReviewInput(review_id="r1", text="ok", rating=7)


def test_review_defaults_product():
    review = ReviewInput(review_id="r1", text="Works well")
    assert review.product_id == "general"


def test_load_settings_defaults_without_file(monkeypatch):
    monkeypatch.delenv("REVIEW_INTEL_CONFIG", raising=False)
    assert load_settings() == Settings()


def test_load_settings_from_yaml(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("models:\n  backend: lite\nauthenticity:\n  fake_threshold: 0.4\n")
    settings = load_settings(config)
    assert settings.models.backend == "lite"
    assert settings.authenticity.fake_threshold == 0.4
    assert settings.priority.max_samples == 3


def test_load_settings_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "missing.yaml")


def test_numeric_helpers():
    assert clamp(1.7) == 1.0
    assert ramp(0.5, 0.0, 1.0) == 0.5
    assert ramp(2.0, 1.0, 1.0) == 1.0
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 0.0])) == 0.0
    rows = normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(rows[0], [0.6, 0.8])
    assert np.allclose(rows[1], [0.0, 0.0])


def test_compile_terms_matches_whole_words():
    pattern = compile_terms(["fire", "well made"])
    assert pattern.search("It caught FIRE yesterday")
    assert pattern.search("very well made")
    assert not pattern.search("firework show")
    assert compile_terms(["", "  "]) is None
