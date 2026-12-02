from dataclasses import dataclass

import numpy as np

from review_intel.features.extractor import ModalityFeatures
from review_intel.fusion.consistency import CrossModalConsistencyChecker
from review_intel.schemas import ConsistencyReport

MODALITIES = ("text", "audio", "image")


@dataclass(frozen=True, slots=True)
class FusionLayout:
    text_dim: int
    audio_dim: int
    image_dim: int

    @property
    def block_sizes(self) -> tuple[int, int, int]:
        return self.text_dim, self.audio_dim, self.image_dim

    @property
    def size(self) -> int:
        return sum(self.block_sizes) + len(MODALITIES)


@dataclass(frozen=True, slots=True)
class FusedRepresentation:
    vector: np.ndarray
    mask: np.ndarray
    consistency: ConsistencyReport


class MultimodalFusion:
    def __init__(
        self,
        layout: FusionLayout,
        consistency: CrossModalConsistencyChecker | None = None,
    ) -> None:
        self._layout = layout
        self._consistency = consistency or CrossModalConsistencyChecker()

    @property
    def layout(self) -> FusionLayout:
        return self._layout

    def fuse(self, features: ModalityFeatures) -> FusedRepresentation:
        embeddings = (features.language, features.audio, features.image)
        blocks = [
            self._block(name, embedding, size)
            for name, embedding, size in zip(
                MODALITIES, embeddings, self._layout.block_sizes, strict=True
            )
        ]
        mask = np.array([embedding is not None for embedding in embeddings], dtype=np.float32)
        vector = np.concatenate([*blocks, mask]).astype(np.float32)
        return FusedRepresentation(
            vector=vector,
            mask=mask,
            consistency=self._consistency.evaluate(features),
        )

    @staticmethod
    def _block(name: str, embedding: np.ndarray | None, size: int) -> np.ndarray:
        if embedding is None:
            return np.zeros(size, dtype=np.float32)
        flat = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if flat.shape[0] != size:
            raise ValueError(f"Expected {name} embedding of size {size}, got {flat.shape[0]}")
        return flat
