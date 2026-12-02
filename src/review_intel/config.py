import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from review_intel import catalog

CONFIG_ENV_VAR = "REVIEW_INTEL_CONFIG"


class ModelSettings(BaseModel):
    backend: Literal["transformer", "lite"] = "transformer"
    device: str = "cpu"
    batch_size: int = Field(default=16, ge=1)
    text_encoder: str = "sentence-transformers/all-distilroberta-v1"
    sentiment: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    aspect_sentiment: str = "yangheng/deberta-v3-base-absa-v1.1"
    ai_detector: str = "openai-community/roberta-base-openai-detector"
    speech_recognition: str = "openai/whisper-small"
    speech_encoder: str = "facebook/wav2vec2-base"
    vision_language: str = "openai/clip-vit-base-patch32"
    generator: str | None = "google/flan-t5-base"
    authenticity_head: str | None = None
    enable_audio: bool = True
    enable_vision: bool = True


class PreprocessingSettings(BaseModel):
    sample_rate: int = Field(default=16_000, gt=0)
    max_audio_seconds: float = Field(default=120.0, gt=0)
    max_image_side: int = Field(default=1024, gt=0)
    language: str | None = "en"


class FusionSettings(BaseModel):
    text_audio_range: tuple[float, float] = (0.2, 0.6)
    text_image_range: tuple[float, float] = (0.15, 0.28)
    consistency_threshold: float = 0.5
    default_audio_dim: int = 768
    default_image_dim: int = 512


class FakeSignalReliability(BaseModel):
    duplicate: float = Field(default=0.9, ge=0, le=1)
    rating_mismatch: float = Field(default=0.6, ge=0, le=1)
    promotional: float = Field(default=0.6, ge=0, le=1)
    cross_modal: float = Field(default=0.45, ge=0, le=1)
    reviewer_burst: float = Field(default=0.5, ge=0, le=1)


class AuthenticitySettings(BaseModel):
    ai_threshold: float = Field(default=0.7, ge=0, le=1)
    fake_threshold: float = Field(default=0.55, ge=0, le=1)
    duplicate_similarity: float = Field(default=0.92, ge=0, le=1)
    ai_model_weight: float = Field(default=0.7, ge=0, le=1)
    head_weight: float = Field(default=0.5, ge=0, le=1)
    reliability: FakeSignalReliability = Field(default_factory=FakeSignalReliability)


class PrioritySettings(BaseModel):
    frequency_weight: float = 0.45
    intensity_weight: float = 0.25
    critical_weight: float = 0.2
    verification_weight: float = 0.1
    critical_threshold: float = 0.75
    high_threshold: float = 0.5
    medium_threshold: float = 0.3
    visual_defect_threshold: float = 0.5
    max_samples: int = Field(default=3, ge=1)


class Settings(BaseModel):
    models: ModelSettings = Field(default_factory=ModelSettings)
    preprocessing: PreprocessingSettings = Field(default_factory=PreprocessingSettings)
    fusion: FusionSettings = Field(default_factory=FusionSettings)
    authenticity: AuthenticitySettings = Field(default_factory=AuthenticitySettings)
    priority: PrioritySettings = Field(default_factory=PrioritySettings)
    aspects: dict[str, list[str]] = Field(
        default_factory=lambda: {k: list(v) for k, v in catalog.ASPECT_LEXICON.items()}
    )
    measures: dict[str, list[str]] = Field(
        default_factory=lambda: {k: list(v) for k, v in catalog.CORRECTIVE_MEASURES.items()}
    )
    critical_terms: list[str] = Field(default_factory=lambda: list(catalog.CRITICAL_TERMS))
    defect_prompts: list[str] = Field(default_factory=lambda: list(catalog.DEFECT_IMAGE_PROMPTS))


def load_settings(path: str | Path | None = None) -> Settings:
    resolved = path or os.getenv(CONFIG_ENV_VAR)
    if not resolved:
        return Settings()
    config_path = Path(resolved)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return Settings.model_validate(data)
