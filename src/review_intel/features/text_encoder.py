from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import HashingVectorizer
from transformers import AutoModel, AutoTokenizer


class RobertaTextEncoder:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-distilroberta-v1",
        device: str = "cpu",
        batch_size: int = 16,
        max_length: int = 256,
    ) -> None:
        self._device = torch.device(device)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name).to(self._device).eval()
        self._batch_size = batch_size
        self._max_length = max_length

    @property
    def dimension(self) -> int:
        return int(self._model.config.hidden_size)

    @torch.inference_mode()
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        batches = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            tokens = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self._max_length,
                return_tensors="pt",
            ).to(self._device)
            hidden = self._model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            batches.append(F.normalize(pooled, dim=-1).cpu().numpy())
        return np.vstack(batches).astype(np.float32)


class HashingTextEncoder:
    def __init__(self, dimension: int = 768) -> None:
        self._dimension = dimension
        self._vectorizer = HashingVectorizer(
            n_features=dimension,
            analyzer="char_wb",
            ngram_range=(3, 5),
            alternate_sign=False,
            norm="l2",
        )

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        return self._vectorizer.transform(list(texts)).toarray().astype(np.float32)
