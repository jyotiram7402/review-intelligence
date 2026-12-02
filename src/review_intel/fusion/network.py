from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from review_intel.fusion.fusion import MODALITIES, FusionLayout
from review_intel.schemas import AuthenticityLabel

AUTHENTICITY_CLASSES: tuple[AuthenticityLabel, ...] = (
    AuthenticityLabel.GENUINE,
    AuthenticityLabel.FAKE,
    AuthenticityLabel.AI_GENERATED,
)


class GatedFusionClassifier(nn.Module):
    def __init__(
        self,
        layout: FusionLayout,
        hidden_dim: int = 256,
        num_classes: int = len(AUTHENTICITY_CLASSES),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.layout = layout
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout = dropout
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Linear(size, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
            for size in layout.block_sizes
        )
        self.gate = nn.Linear(hidden_dim * len(MODALITIES), len(MODALITIES))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim + len(MODALITIES), hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        *blocks, mask = torch.split(fused, [*self.layout.block_sizes, len(MODALITIES)], dim=-1)
        projected = torch.stack(
            [projection(block) for projection, block in zip(self.projections, blocks, strict=True)],
            dim=1,
        )
        gate_logits = self.gate(projected.flatten(start_dim=1))
        weights = torch.softmax(gate_logits.masked_fill(mask == 0, -1e4), dim=-1) * mask
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        pooled = (weights.unsqueeze(-1) * projected).sum(dim=1)
        return self.classifier(torch.cat([pooled, mask], dim=-1))


def save_classifier(model: GatedFusionClassifier, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "layout": asdict(model.layout),
            "hidden_dim": model.hidden_dim,
            "num_classes": model.num_classes,
            "dropout": model.dropout,
            "state_dict": model.state_dict(),
        },
        target,
    )
    return target


def load_classifier(path: str | Path, device: str = "cpu") -> GatedFusionClassifier:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    model = GatedFusionClassifier(
        FusionLayout(**checkpoint["layout"]),
        hidden_dim=checkpoint["hidden_dim"],
        num_classes=checkpoint["num_classes"],
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


class AuthenticityHead:
    def __init__(self, model: GatedFusionClassifier, device: str = "cpu") -> None:
        self._device = torch.device(device)
        self._model = model.to(self._device).eval()

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> "AuthenticityHead":
        return cls(load_classifier(path, device), device)

    @property
    def layout(self) -> FusionLayout:
        return self._model.layout

    @torch.inference_mode()
    def predict_proba(self, vectors: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(np.atleast_2d(vectors), dtype=torch.float32, device=self._device)
        return torch.softmax(self._model(tensor), dim=-1).cpu().numpy()
