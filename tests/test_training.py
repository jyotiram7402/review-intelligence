import numpy as np
import pytest

from review_intel.fusion.fusion import FusionLayout
from review_intel.fusion.network import AuthenticityHead
from review_intel.schemas import AuthenticityLabel
from review_intel.training.authenticity import (
    TrainingConfig,
    load_labelled_reviews,
    parse_label,
    train_authenticity_head,
)

LAYOUT = FusionLayout(text_dim=6, audio_dim=2, image_dim=2)


def synthetic_dataset(samples_per_class: int = 20):
    rng = np.random.default_rng(0)
    vectors, labels = [], []
    for label in range(3):
        for _ in range(samples_per_class):
            text = rng.normal(0, 0.1, 6)
            text[label] += 1.0
            vectors.append(np.concatenate([text, np.zeros(4), [1.0, 0.0, 0.0]]))
            labels.append(label)
    return np.asarray(vectors, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def test_parse_label_aliases():
    assert parse_label("Real") == AuthenticityLabel.GENUINE
    assert parse_label("CG") == AuthenticityLabel.AI_GENERATED
    assert parse_label("spam") == AuthenticityLabel.FAKE
    with pytest.raises(ValueError):
        parse_label("maybe")


def test_load_labelled_reviews(tmp_path):
    path = tmp_path / "train.csv"
    path.write_text("text,label\nGreat phone,OR\nBest ever buy now,fake\nSeamless design,CG\n")
    reviews, labels = load_labelled_reviews(path)
    assert [review.review_id for review in reviews] == ["train-0", "train-1", "train-2"]
    assert labels.tolist() == [0, 1, 2]


def test_training_learns_separable_classes(tmp_path):
    vectors, labels = synthetic_dataset()
    result = train_authenticity_head(
        vectors,
        labels,
        LAYOUT,
        tmp_path / "head.pt",
        TrainingConfig(epochs=30, hidden_dim=16, batch_size=8, learning_rate=1e-2),
    )
    head = AuthenticityHead.from_checkpoint(result.checkpoint)

    assert result.checkpoint.is_file()
    assert result.validation_macro_f1 >= 0.8
    assert result.train_size + result.validation_size == len(labels)
    assert head.predict_proba(vectors[:3]).shape == (3, 3)


def test_training_rejects_tiny_dataset(tmp_path):
    with pytest.raises(ValueError):
        train_authenticity_head(
            np.zeros((1, LAYOUT.size), dtype=np.float32),
            np.zeros(1, dtype=np.int64),
            LAYOUT,
            tmp_path / "head.pt",
        )
