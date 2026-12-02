from collections.abc import Sequence

import numpy as np

from review_intel.analysis.ai_detection import AIGeneratedTextDetector
from review_intel.analysis.context import AuthenticityContext
from review_intel.analysis.fake_detection import FakeReviewDetector
from review_intel.config import AuthenticitySettings
from review_intel.fusion.network import AUTHENTICITY_CLASSES, AuthenticityHead
from review_intel.schemas import AuthenticityLabel, AuthenticityResult
from review_intel.utils import clamp

_FAKE_INDEX = AUTHENTICITY_CLASSES.index(AuthenticityLabel.FAKE)
_AI_INDEX = AUTHENTICITY_CLASSES.index(AuthenticityLabel.AI_GENERATED)


class AuthenticityAnalyzer:
    def __init__(
        self,
        ai_detector: AIGeneratedTextDetector,
        fake_detector: FakeReviewDetector,
        settings: AuthenticitySettings | None = None,
        head: AuthenticityHead | None = None,
    ) -> None:
        self._ai_detector = ai_detector
        self._fake_detector = fake_detector
        self._settings = settings or AuthenticitySettings()
        self._head = head

    def analyze(self, contexts: Sequence[AuthenticityContext]) -> list[AuthenticityResult]:
        if not contexts:
            return []
        ai_scores = self._ai_detector.score([context.text for context in contexts])
        fake_signals = self._fake_detector.score(contexts)
        head_probabilities = self._head_probabilities(contexts)

        results = []
        for index, ((ai_probability, ai_signals), signals) in enumerate(
            zip(ai_scores, fake_signals, strict=True)
        ):
            fake_probability = self._fake_detector.probability(signals)
            combined_signals = {**ai_signals, **{f"fake_{k}": v for k, v in signals.items()}}
            if head_probabilities is not None:
                weight = self._settings.head_weight
                head_fake = float(head_probabilities[index, _FAKE_INDEX])
                head_ai = float(head_probabilities[index, _AI_INDEX])
                combined_signals["head_fake"] = round(head_fake, 4)
                combined_signals["head_ai"] = round(head_ai, 4)
                fake_probability = (1 - weight) * fake_probability + weight * head_fake
                ai_probability = (1 - weight) * ai_probability + weight * head_ai
            results.append(
                AuthenticityResult(
                    label=self._label(ai_probability, fake_probability),
                    ai_probability=round(clamp(ai_probability), 4),
                    fake_probability=round(clamp(fake_probability), 4),
                    signals=combined_signals,
                )
            )
        return results

    def _label(self, ai_probability: float, fake_probability: float) -> AuthenticityLabel:
        if ai_probability >= self._settings.ai_threshold:
            return AuthenticityLabel.AI_GENERATED
        if fake_probability >= self._settings.fake_threshold:
            return AuthenticityLabel.FAKE
        return AuthenticityLabel.GENUINE

    def _head_probabilities(self, contexts: Sequence[AuthenticityContext]) -> np.ndarray | None:
        if self._head is None or any(context.fused_vector is None for context in contexts):
            return None
        return self._head.predict_proba(np.stack([context.fused_vector for context in contexts]))
