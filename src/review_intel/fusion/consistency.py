from review_intel.config import FusionSettings
from review_intel.features.extractor import ModalityFeatures
from review_intel.schemas import ConsistencyReport
from review_intel.utils import cosine_similarity, ramp


class CrossModalConsistencyChecker:
    def __init__(self, settings: FusionSettings | None = None) -> None:
        self._settings = settings or FusionSettings()

    def evaluate(self, features: ModalityFeatures) -> ConsistencyReport:
        text_audio = None
        text_image = None
        normalized: list[float] = []

        if features.text is not None and features.transcript is not None:
            text_audio = cosine_similarity(features.text, features.transcript)
            normalized.append(ramp(text_audio, *self._settings.text_audio_range))

        if features.caption is not None and features.image is not None:
            text_image = cosine_similarity(features.caption, features.image)
            normalized.append(ramp(text_image, *self._settings.text_image_range))

        score = min(normalized) if normalized else 1.0
        return ConsistencyReport(
            text_audio=None if text_audio is None else round(text_audio, 4),
            text_image=None if text_image is None else round(text_image, 4),
            score=round(score, 4),
            consistent=score >= self._settings.consistency_threshold,
        )
