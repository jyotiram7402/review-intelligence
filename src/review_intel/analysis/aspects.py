import re
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np
from transformers import pipeline

from review_intel.analysis.sentiment import to_sentiment_score
from review_intel.interfaces import AspectPolarityModel, SentimentModel
from review_intel.schemas import AspectSentiment, Sentiment, SentimentScore
from review_intel.utils import compile_terms


class AspectExtractor:
    def __init__(self, lexicon: Mapping[str, Sequence[str]]) -> None:
        patterns = {aspect: compile_terms(terms) for aspect, terms in lexicon.items()}
        self._patterns: dict[str, re.Pattern[str]] = {
            aspect: pattern for aspect, pattern in patterns.items() if pattern is not None
        }

    @property
    def aspects(self) -> list[str]:
        return list(self._patterns)

    def extract(self, sentences: Sequence[str]) -> list[tuple[str, str]]:
        return [
            (aspect, sentence)
            for sentence in sentences
            for aspect, pattern in self._patterns.items()
            if pattern.search(sentence)
        ]


class TransformerAspectPolarityModel:
    def __init__(
        self,
        model_name: str = "yangheng/deberta-v3-base-absa-v1.1",
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self._pipeline = pipeline("text-classification", model=model_name, device=device)
        self._batch_size = batch_size

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[SentimentScore]:
        if not pairs:
            return []
        inputs = [
            {"text": sentence, "text_pair": aspect.replace("_", " ")} for aspect, sentence in pairs
        ]
        outputs = self._pipeline(
            inputs,
            top_k=None,
            batch_size=self._batch_size,
            truncation=True,
            max_length=256,
        )
        return [to_sentiment_score(output) for output in outputs]


class SentenceAspectPolarityModel:
    def __init__(self, sentiment_model: SentimentModel) -> None:
        self._sentiment_model = sentiment_model

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[SentimentScore]:
        sentences = list(dict.fromkeys(sentence for _, sentence in pairs))
        scores = dict(zip(sentences, self._sentiment_model.predict(sentences), strict=True))
        return [scores[sentence] for _, sentence in pairs]


class AspectSentimentAnalyzer:
    def __init__(
        self,
        extractor: AspectExtractor,
        polarity_model: AspectPolarityModel,
        neutral_band: float = 0.15,
    ) -> None:
        self._extractor = extractor
        self._polarity_model = polarity_model
        self._neutral_band = neutral_band

    def analyze(self, sentences: Sequence[str]) -> list[AspectSentiment]:
        return self.analyze_many([sentences])[0]

    def analyze_many(self, documents: Sequence[Sequence[str]]) -> list[list[AspectSentiment]]:
        owners: list[int] = []
        pairs: list[tuple[str, str]] = []
        for owner, sentences in enumerate(documents):
            for pair in self._extractor.extract(sentences):
                owners.append(owner)
                pairs.append(pair)

        results: list[list[AspectSentiment]] = [[] for _ in documents]
        if not pairs:
            return results

        grouped: dict[tuple[int, str], list[tuple[str, SentimentScore]]] = defaultdict(list)
        scores = self._polarity_model.predict(pairs)
        for owner, (aspect, sentence), score in zip(owners, pairs, scores, strict=True):
            grouped[(owner, aspect)].append((sentence, score))

        for (owner, aspect), observations in grouped.items():
            results[owner].append(self._aggregate(aspect, observations))
        return results

    def _aggregate(
        self, aspect: str, observations: Sequence[tuple[str, SentimentScore]]
    ) -> AspectSentiment:
        polarity = float(np.mean([score.polarity for _, score in observations]))
        confidence = float(np.mean([score.confidence for _, score in observations]))
        if polarity > self._neutral_band:
            sentiment = Sentiment.POSITIVE
        elif polarity < -self._neutral_band:
            sentiment = Sentiment.NEGATIVE
        else:
            sentiment = Sentiment.NEUTRAL
        evidence = max(observations, key=lambda item: abs(item[1].polarity))[0]
        return AspectSentiment(
            aspect=aspect,
            sentiment=sentiment,
            polarity=round(polarity, 4),
            confidence=round(confidence, 4),
            evidence=evidence,
        )
