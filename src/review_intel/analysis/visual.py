from collections.abc import Sequence

import numpy as np

from review_intel import catalog
from review_intel.interfaces import VisionLanguageEncoder
from review_intel.schemas import VisualFindings
from review_intel.utils import normalize_rows


class VisualDefectInspector:
    def __init__(
        self,
        encoder: VisionLanguageEncoder,
        defect_prompts: Sequence[str] = catalog.DEFECT_IMAGE_PROMPTS,
        reference_prompt: str = catalog.REFERENCE_IMAGE_PROMPT,
        temperature: float = 100.0,
        detection_threshold: float = 0.5,
    ) -> None:
        if not defect_prompts:
            raise ValueError("At least one defect prompt is required")
        self._encoder = encoder
        self._defect_prompts = tuple(defect_prompts)
        self._reference_prompt = reference_prompt
        self._temperature = temperature
        self._detection_threshold = detection_threshold
        self._prompt_matrix: np.ndarray | None = None

    def inspect(self, image_embedding: np.ndarray) -> VisualFindings:
        image = np.asarray(image_embedding, dtype=np.float32)
        norm = float(np.linalg.norm(image))
        if norm == 0.0:
            return VisualFindings(defect_probability=0.0)
        similarities = self._prompts() @ (image / norm)
        margins = self._temperature * (similarities[1:] - similarities[0])
        probabilities = 1.0 / (1.0 + np.exp(-margins))
        top = int(np.argmax(probabilities))
        defect_probability = float(probabilities[top])
        return VisualFindings(
            defect_probability=round(defect_probability, 4),
            top_finding=(
                self._defect_prompts[top]
                if defect_probability >= self._detection_threshold
                else None
            ),
            scores={
                prompt: round(float(score), 4)
                for prompt, score in zip(self._defect_prompts, probabilities, strict=True)
            },
        )

    def _prompts(self) -> np.ndarray:
        if self._prompt_matrix is None:
            embeddings = self._encoder.encode_texts([self._reference_prompt, *self._defect_prompts])
            self._prompt_matrix = normalize_rows(embeddings)
        return self._prompt_matrix
