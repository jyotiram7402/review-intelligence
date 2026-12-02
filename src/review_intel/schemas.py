from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class AuthenticityLabel(str, Enum):
    GENUINE = "genuine"
    FAKE = "fake"
    AI_GENERATED = "ai_generated"


class PriorityLevel(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ReviewInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    review_id: str = Field(min_length=1)
    product_id: str = "general"
    text: str | None = None
    audio_path: str | None = None
    image_path: str | None = None
    rating: float | None = Field(default=None, ge=1, le=5)
    reviewer_id: str | None = None

    @model_validator(mode="after")
    def _require_content(self) -> ReviewInput:
        if not (self.text or self.audio_path or self.image_path):
            raise ValueError("A review needs text, audio or image content")
        return self


class SentimentScore(BaseModel):
    label: Sentiment
    confidence: float
    polarity: float

    @classmethod
    def neutral(cls) -> SentimentScore:
        return cls(label=Sentiment.NEUTRAL, confidence=0.0, polarity=0.0)


class AspectSentiment(BaseModel):
    aspect: str
    sentiment: Sentiment
    polarity: float
    confidence: float
    evidence: str


class ConsistencyReport(BaseModel):
    text_audio: float | None = None
    text_image: float | None = None
    score: float = 1.0
    consistent: bool = True


class VisualFindings(BaseModel):
    defect_probability: float
    top_finding: str | None = None
    scores: dict[str, float] = Field(default_factory=dict)


class AuthenticityResult(BaseModel):
    label: AuthenticityLabel
    ai_probability: float
    fake_probability: float
    signals: dict[str, float] = Field(default_factory=dict)

    @property
    def is_genuine(self) -> bool:
        return self.label == AuthenticityLabel.GENUINE


class ReviewAnalysis(BaseModel):
    review_id: str
    product_id: str
    rating: float | None = None
    text: str = ""
    transcript: str | None = None
    sentiment: SentimentScore
    aspects: list[AspectSentiment] = Field(default_factory=list)
    authenticity: AuthenticityResult
    consistency: ConsistencyReport = Field(default_factory=ConsistencyReport)
    visual: VisualFindings | None = None

    @property
    def content(self) -> str:
        return " ".join(part for part in (self.text, self.transcript) if part)

    def aspects_with(self, sentiment: Sentiment) -> list[AspectSentiment]:
        return [aspect for aspect in self.aspects if aspect.sentiment == sentiment]


class AdvertisementContent(BaseModel):
    product_id: str
    headline: str
    tagline: str
    body: str
    highlights: list[str] = Field(default_factory=list)
    testimonials: list[str] = Field(default_factory=list)
    supporting_reviews: int = 0


class ComplaintIssue(BaseModel):
    product_id: str
    aspect: str
    grievance_count: int
    severity_score: float
    priority: PriorityLevel
    intensity: float
    verified_count: int
    critical_terms: list[str] = Field(default_factory=list)
    sample_complaints: list[str] = Field(default_factory=list)
    recommended_measures: list[str] = Field(default_factory=list)
    review_ids: list[str] = Field(default_factory=list)


class ReportSummary(BaseModel):
    total_reviews: int = 0
    genuine: int = 0
    fake: int = 0
    ai_generated: int = 0
    sentiment_distribution: dict[str, int] = Field(default_factory=dict)
    aspect_distribution: dict[str, dict[str, int]] = Field(default_factory=dict)


class IntelligenceReport(BaseModel):
    summary: ReportSummary = Field(default_factory=ReportSummary)
    reviews: list[ReviewAnalysis] = Field(default_factory=list)
    advertisements: list[AdvertisementContent] = Field(default_factory=list)
    complaints: list[ComplaintIssue] = Field(default_factory=list)
