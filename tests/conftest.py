from collections.abc import Sequence

import pytest

from review_intel.config import ModelSettings, Settings
from review_intel.schemas import (
    AspectSentiment,
    AuthenticityLabel,
    AuthenticityResult,
    ReviewAnalysis,
    Sentiment,
    SentimentScore,
    VisualFindings,
)


def build_analysis(
    review_id: str,
    *,
    product_id: str = "P1",
    text: str = "",
    sentiment: Sentiment = Sentiment.NEUTRAL,
    polarity: float = 0.0,
    aspects: Sequence[tuple[str, Sentiment, float, str]] = (),
    label: AuthenticityLabel = AuthenticityLabel.GENUINE,
    rating: float | None = None,
    visual: VisualFindings | None = None,
) -> ReviewAnalysis:
    return ReviewAnalysis(
        review_id=review_id,
        product_id=product_id,
        rating=rating,
        text=text,
        sentiment=SentimentScore(label=sentiment, confidence=0.9, polarity=polarity),
        aspects=[
            AspectSentiment(
                aspect=name,
                sentiment=aspect_sentiment,
                polarity=aspect_polarity,
                confidence=0.9,
                evidence=evidence,
            )
            for name, aspect_sentiment, aspect_polarity, evidence in aspects
        ],
        authenticity=AuthenticityResult(label=label, ai_probability=0.0, fake_probability=0.0),
        visual=visual,
    )


@pytest.fixture
def analysis_factory():
    return build_analysis


@pytest.fixture
def lite_settings() -> Settings:
    return Settings(
        models=ModelSettings(
            backend="lite", enable_audio=False, enable_vision=False, generator=None
        )
    )


@pytest.fixture
def lite_pipeline(lite_settings):
    from review_intel.factory import build_pipeline

    return build_pipeline(lite_settings)
