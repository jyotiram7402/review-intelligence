from collections import Counter
from collections.abc import Sequence

import numpy as np

from review_intel import catalog
from review_intel.analysis.context import AuthenticityContext
from review_intel.config import AuthenticitySettings
from review_intel.utils import clamp, normalize_rows, ramp

SIGNALS = ("duplicate", "rating_mismatch", "promotional", "cross_modal", "reviewer_burst")


class FakeReviewDetector:
    def __init__(
        self,
        settings: AuthenticitySettings | None = None,
        promotional_terms: Sequence[str] = catalog.PROMOTIONAL_TERMS,
    ) -> None:
        self._settings = settings or AuthenticitySettings()
        self._promotional_terms = tuple(term.lower() for term in promotional_terms)

    def score(self, contexts: Sequence[AuthenticityContext]) -> list[dict[str, float]]:
        duplicates = self._duplicate_scores(contexts)
        bursts = self._reviewer_burst_scores(contexts)
        return [
            {
                "duplicate": duplicate,
                "rating_mismatch": self._rating_mismatch(context),
                "promotional": self._promotional(context.text),
                "cross_modal": round(clamp(1.0 - context.consistency.score), 4),
                "reviewer_burst": burst,
            }
            for context, duplicate, burst in zip(contexts, duplicates, bursts, strict=True)
        ]

    def probability(self, signals: dict[str, float]) -> float:
        reliability = self._settings.reliability.model_dump()
        genuine_likelihood = 1.0
        for name in SIGNALS:
            genuine_likelihood *= 1.0 - reliability[name] * clamp(signals.get(name, 0.0))
        return clamp(1.0 - genuine_likelihood)

    def _duplicate_scores(self, contexts: Sequence[AuthenticityContext]) -> list[float]:
        scores = [0.0] * len(contexts)
        indices = [i for i, context in enumerate(contexts) if context.embedding is not None]
        if len(indices) < 2:
            return scores
        matrix = normalize_rows(np.stack([contexts[i].embedding for i in indices]))
        similarity = matrix @ matrix.T
        np.fill_diagonal(similarity, -1.0)
        threshold = self._settings.duplicate_similarity
        for row, index in enumerate(indices):
            scores[index] = round(ramp(float(similarity[row].max()), threshold - 0.1, threshold), 4)
        return scores

    @staticmethod
    def _reviewer_burst_scores(contexts: Sequence[AuthenticityContext]) -> list[float]:
        counts = Counter(
            (context.reviewer_id, context.product_id) for context in contexts if context.reviewer_id
        )
        return [
            round(ramp(counts[(context.reviewer_id, context.product_id)], 1, 4), 4)
            if context.reviewer_id
            else 0.0
            for context in contexts
        ]

    @staticmethod
    def _rating_mismatch(context: AuthenticityContext) -> float:
        if context.rating is None or not context.text:
            return 0.0
        expected = (context.rating - 3.0) / 2.0
        return round(ramp(abs(expected - context.polarity), 0.8, 1.6), 4)

    def _promotional(self, text: str) -> float:
        words = text.split()
        if not words:
            return 0.0
        lowered = text.lower()
        hits = sum(term in lowered for term in self._promotional_terms)
        shouting = sum(1 for word in words if len(word) > 2 and word.isupper()) / len(words)
        exclamations = text.count("!") / len(words)
        score = 0.5 * hits + 0.5 * ramp(shouting, 0.1, 0.4) + 0.5 * ramp(exclamations, 0.1, 0.4)
        return round(clamp(score), 4)
