from collections.abc import Mapping, Sequence
from typing import Any

from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from review_intel.schemas import Sentiment, SentimentScore

_LABEL_ALIASES = {
    "label_0": "negative",
    "label_1": "neutral",
    "label_2": "positive",
    "neg": "negative",
    "neu": "neutral",
    "pos": "positive",
}
_KNOWN_LABELS = {sentiment.value for sentiment in Sentiment}


def to_sentiment_score(predictions: Sequence[Mapping[str, Any]]) -> SentimentScore:
    distribution: dict[str, float] = {}
    for prediction in predictions:
        label = str(prediction["label"]).strip().lower()
        label = _LABEL_ALIASES.get(label, label)
        if label in _KNOWN_LABELS:
            distribution[label] = distribution.get(label, 0.0) + float(prediction["score"])
    if not distribution:
        return SentimentScore.neutral()
    label = max(distribution, key=distribution.__getitem__)
    polarity = distribution.get("positive", 0.0) - distribution.get("negative", 0.0)
    return SentimentScore(
        label=Sentiment(label),
        confidence=round(distribution[label], 4),
        polarity=round(polarity, 4),
    )


class TransformerSentimentModel:
    def __init__(
        self,
        model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest",
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self._pipeline = pipeline("text-classification", model=model_name, device=device)
        self._batch_size = batch_size

    def predict(self, texts: Sequence[str]) -> list[SentimentScore]:
        if not texts:
            return []
        outputs = self._pipeline(
            list(texts),
            top_k=None,
            batch_size=self._batch_size,
            truncation=True,
            max_length=512,
        )
        return [to_sentiment_score(output) for output in outputs]


class LexiconSentimentModel:
    def __init__(self, neutral_band: float = 0.05) -> None:
        self._analyzer = SentimentIntensityAnalyzer()
        self._neutral_band = neutral_band

    def predict(self, texts: Sequence[str]) -> list[SentimentScore]:
        return [self._score(text) for text in texts]

    def _score(self, text: str) -> SentimentScore:
        compound = float(self._analyzer.polarity_scores(text)["compound"])
        if compound >= self._neutral_band:
            label, confidence = Sentiment.POSITIVE, abs(compound)
        elif compound <= -self._neutral_band:
            label, confidence = Sentiment.NEGATIVE, abs(compound)
        else:
            label, confidence = Sentiment.NEUTRAL, 1.0 - abs(compound)
        return SentimentScore(
            label=label, confidence=round(confidence, 4), polarity=round(compound, 4)
        )
