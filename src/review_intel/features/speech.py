import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoFeatureExtractor, AutoModel, pipeline


class WhisperTranscriber:
    def __init__(
        self,
        model_name: str = "openai/whisper-small",
        device: str = "cpu",
        language: str | None = "en",
    ) -> None:
        self._pipeline = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=device,
            chunk_length_s=30,
        )
        self._generate_kwargs = {"task": "transcribe"}
        if language:
            self._generate_kwargs["language"] = language

    def transcribe(self, waveform: np.ndarray, sample_rate: int) -> str:
        if waveform.size == 0:
            return ""
        result = self._pipeline(
            {"raw": waveform.astype(np.float32), "sampling_rate": sample_rate},
            generate_kwargs=self._generate_kwargs,
        )
        return str(result["text"]).strip()


class Wav2VecAudioEncoder:
    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base",
        device: str = "cpu",
        max_seconds: float = 30.0,
    ) -> None:
        self._device = torch.device(device)
        self._extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name).to(self._device).eval()
        self._max_seconds = max_seconds

    @property
    def dimension(self) -> int:
        return int(self._model.config.hidden_size)

    @torch.inference_mode()
    def encode(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        clip = waveform[: int(self._max_seconds * sample_rate)].astype(np.float32)
        if clip.size == 0:
            return np.zeros(self.dimension, dtype=np.float32)
        inputs = self._extractor(clip, sampling_rate=sample_rate, return_tensors="pt")
        hidden = self._model(inputs["input_values"].to(self._device)).last_hidden_state
        pooled = F.normalize(hidden.mean(dim=1), dim=-1)
        return pooled.squeeze(0).cpu().numpy().astype(np.float32)
