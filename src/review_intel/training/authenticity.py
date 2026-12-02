import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from review_intel.data_io import load_records, record_to_review
from review_intel.factory import FeatureStack
from review_intel.fusion.fusion import FusionLayout
from review_intel.fusion.network import (
    AUTHENTICITY_CLASSES,
    GatedFusionClassifier,
    save_classifier,
)
from review_intel.schemas import AuthenticityLabel, ReviewInput

logger = logging.getLogger(__name__)

LABEL_ALIASES: dict[str, AuthenticityLabel] = {
    "genuine": AuthenticityLabel.GENUINE,
    "real": AuthenticityLabel.GENUINE,
    "human": AuthenticityLabel.GENUINE,
    "original": AuthenticityLabel.GENUINE,
    "or": AuthenticityLabel.GENUINE,
    "0": AuthenticityLabel.GENUINE,
    "fake": AuthenticityLabel.FAKE,
    "spam": AuthenticityLabel.FAKE,
    "deceptive": AuthenticityLabel.FAKE,
    "1": AuthenticityLabel.FAKE,
    "ai_generated": AuthenticityLabel.AI_GENERATED,
    "ai": AuthenticityLabel.AI_GENERATED,
    "generated": AuthenticityLabel.AI_GENERATED,
    "computer_generated": AuthenticityLabel.AI_GENERATED,
    "cg": AuthenticityLabel.AI_GENERATED,
    "2": AuthenticityLabel.AI_GENERATED,
}


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    epochs: int = 15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 32
    validation_split: float = 0.2
    hidden_dim: int = 256
    dropout: float = 0.2
    seed: int = 42
    device: str = "cpu"


@dataclass(frozen=True, slots=True)
class TrainingResult:
    checkpoint: Path
    best_epoch: int
    validation_accuracy: float
    validation_macro_f1: float
    train_size: int
    validation_size: int


def parse_label(value: str) -> AuthenticityLabel:
    key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in LABEL_ALIASES:
        raise ValueError(f"Unknown authenticity label: {value!r}")
    return LABEL_ALIASES[key]


def load_labelled_reviews(path: str | Path) -> tuple[list[ReviewInput], np.ndarray]:
    source = Path(path)
    base_dir = source.resolve().parent
    reviews: list[ReviewInput] = []
    labels: list[int] = []
    for index, record in enumerate(load_records(source)):
        if "label" not in record:
            raise ValueError("Training data requires a 'label' column")
        payload = dict(record)
        payload.setdefault("review_id", f"train-{index}")
        if not str(payload["review_id"]).strip():
            payload["review_id"] = f"train-{index}"
        reviews.append(record_to_review(payload, base_dir))
        labels.append(AUTHENTICITY_CLASSES.index(parse_label(record["label"])))
    return reviews, np.asarray(labels, dtype=np.int64)


def encode_reviews(
    stack: FeatureStack, reviews: Sequence[ReviewInput], batch_size: int = 64
) -> np.ndarray:
    vectors: list[np.ndarray] = []
    for start in range(0, len(reviews), batch_size):
        prepared = [stack.preprocessor.prepare(r) for r in reviews[start : start + batch_size]]
        features = stack.extractor.extract(prepared)
        vectors.extend(stack.fusion.fuse(feature).vector for feature in features)
        logger.info("Encoded %d/%d reviews", min(start + batch_size, len(reviews)), len(reviews))
    return np.stack(vectors).astype(np.float32)


def train_authenticity_head(
    vectors: np.ndarray,
    labels: np.ndarray,
    layout: FusionLayout,
    output_path: str | Path,
    config: TrainingConfig | None = None,
) -> TrainingResult:
    config = config or TrainingConfig()
    if len(vectors) != len(labels):
        raise ValueError("Vectors and labels must have the same length")
    if len(labels) < 2:
        raise ValueError("At least two labelled reviews are required for training")

    torch.manual_seed(config.seed)
    order = np.random.default_rng(config.seed).permutation(len(labels))
    validation_size = min(len(labels) - 1, max(1, int(len(labels) * config.validation_split)))
    validation_idx, train_idx = order[:validation_size], order[validation_size:]

    device = torch.device(config.device)
    num_classes = len(AUTHENTICITY_CLASSES)
    model = GatedFusionClassifier(layout, config.hidden_dim, num_classes, config.dropout).to(device)

    counts = np.bincount(labels[train_idx], minlength=num_classes).astype(np.float32)
    class_weights = counts.sum() / (np.maximum(counts, 1.0) * num_classes)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loader = DataLoader(
        TensorDataset(torch.from_numpy(vectors[train_idx]), torch.from_numpy(labels[train_idx])),
        batch_size=config.batch_size,
        shuffle=True,
    )
    validation_x = torch.from_numpy(vectors[validation_idx]).to(device)
    validation_y = labels[validation_idx]

    best_f1, best_accuracy, best_epoch = -1.0, 0.0, 0
    best_state: dict[str, torch.Tensor] = {}
    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x.to(device)), batch_y.to(device))
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_y)

        model.eval()
        with torch.inference_mode():
            predictions = model(validation_x).argmax(dim=-1).cpu().numpy()
        macro_f1 = float(
            f1_score(
                validation_y,
                predictions,
                average="macro",
                labels=list(range(num_classes)),
                zero_division=0,
            )
        )
        accuracy = float(accuracy_score(validation_y, predictions))
        logger.info(
            "Epoch %d/%d loss=%.4f val_acc=%.4f val_macro_f1=%.4f",
            epoch,
            config.epochs,
            running_loss / len(train_idx),
            accuracy,
            macro_f1,
        )
        if macro_f1 > best_f1:
            best_f1, best_accuracy, best_epoch = macro_f1, accuracy, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    checkpoint = save_classifier(model.cpu(), output_path)
    return TrainingResult(
        checkpoint=checkpoint,
        best_epoch=best_epoch,
        validation_accuracy=round(best_accuracy, 4),
        validation_macro_f1=round(best_f1, 4),
        train_size=len(train_idx),
        validation_size=len(validation_idx),
    )
