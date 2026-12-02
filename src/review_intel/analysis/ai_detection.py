import re
from collections.abc import Sequence

import numpy as np
from transformers import pipeline

from review_intel import catalog
from review_intel.interfaces import AIDetectorModel
from review_intel.preprocessing.text import split_sentences
from review_intel.utils import clamp, ramp

_AI_LABELS = {"fake", "ai", "machine", "generated", "ai-generated", "chatgpt", "gpt"}
_INFORMAL_MARKERS = re.compile(r"[!?]{2,}|\b(?:lol|omg|tbh|idk|gonna|wanna|kinda|pls|u)\b|\bi\b")


class TransformerAIDetector:
    def __init__(
        self,
        model_name: str = "openai-community/roberta-base-openai-detector",
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self._pipeline = pipeline("text-classification", model=model_name, device=device)
        self._batch_size = batch_size

    def predict(self, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        outputs = self._pipeline(
            list(texts),
            top_k=None,
            batch_size=self._batch_size,
            truncation=True,
            max_length=512,
        )
        return [
            clamp(sum(item["score"] for item in output if item["label"].lower() in _AI_LABELS))
            for output in outputs
        ]


class StylometricProfiler:
    def __init__(
        self,
        template_phrases: Sequence[str] = catalog.AI_TEMPLATE_PHRASES,
        min_words: int = 8,
        full_confidence_words: int = 40,
    ) -> None:
        self._template_phrases = tuple(phrase.lower() for phrase in template_phrases)
        self._min_words = min_words
        self._full_confidence_words = full_confidence_words

    def profile(self, text: str) -> dict[str, float]:
        lengths = [len(sentence.split()) for sentence in split_sentences(text)]
        if len(lengths) >= 3:
            variation = float(np.std(lengths) / max(np.mean(lengths), 1.0))
            uniformity = 1.0 - ramp(variation, 0.25, 0.65)
        else:
            uniformity = 0.0
        lowered = text.lower()
        hits = sum(phrase in lowered for phrase in self._template_phrases)
        return {
            "uniformity": round(uniformity, 4),
            "template_phrases": round(ramp(hits, 0, 3), 4),
            "informality": 1.0 if _INFORMAL_MARKERS.search(text) else 0.0,
        }

    def likelihood(self, text: str, profile: dict[str, float]) -> float:
        base = (
            0.45 * profile["template_phrases"]
            + 0.4 * profile["uniformity"]
            + 0.15 * (1.0 - profile["informality"])
        )
        evidence = ramp(len(text.split()), self._min_words, self._full_confidence_words)
        return clamp(base * (0.4 + 0.6 * evidence))


class AIGeneratedTextDetector:
    def __init__(
        self,
        model: AIDetectorModel | None = None,
        profiler: StylometricProfiler | None = None,
        model_weight: float = 0.7,
    ) -> None:
        self._model = model
        self._profiler = profiler or StylometricProfiler()
        self._model_weight = model_weight if model is not None else 0.0

    def score(self, texts: Sequence[str]) -> list[tuple[float, dict[str, float]]]:
        results: list[tuple[float, dict[str, float]]] = [(0.0, {}) for _ in texts]
        indices = [index for index, text in enumerate(texts) if text.strip()]
        if not indices:
            return results
        model_scores = self._model.predict([texts[i] for i in indices]) if self._model else None
        for position, index in enumerate(indices):
            text = texts[index]
            profile = self._profiler.profile(text)
            stylometric = self._profiler.likelihood(text, profile)
            signals = {f"ai_{name}": value for name, value in profile.items()}
            signals["ai_stylometric"] = round(stylometric, 4)
            probability = stylometric
            if model_scores is not None:
                model_score = float(model_scores[position])
                signals["ai_model"] = round(model_score, 4)
                weight = self._model_weight
                probability = weight * model_score + (1 - weight) * stylometric
            results[index] = (clamp(probability), signals)
        return results
