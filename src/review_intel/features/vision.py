from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class ClipEncoder:
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str = "cpu",
    ) -> None:
        self._device = torch.device(device)
        self._processor = CLIPProcessor.from_pretrained(model_name)
        self._model = CLIPModel.from_pretrained(model_name).to(self._device).eval()

    @property
    def dimension(self) -> int:
        return int(self._model.config.projection_dim)

    @torch.inference_mode()
    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dimension), dtype=np.float32)
        inputs = self._processor(images=list(images), return_tensors="pt").to(self._device)
        features = self._model.get_image_features(**inputs)
        return F.normalize(features, dim=-1).cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        inputs = self._processor(
            text=list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(self._device)
        features = self._model.get_text_features(**inputs)
        return F.normalize(features, dim=-1).cpu().numpy().astype(np.float32)
