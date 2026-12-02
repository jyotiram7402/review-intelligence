import logging
from collections import Counter, defaultdict
from collections.abc import Sequence

from review_intel.analysis.aspects import AspectSentimentAnalyzer
from review_intel.analysis.authenticity import AuthenticityAnalyzer
from review_intel.analysis.context import AuthenticityContext
from review_intel.analysis.visual import VisualDefectInspector
from review_intel.features.extractor import FeatureExtractor, ModalityFeatures
from review_intel.fusion.fusion import MultimodalFusion
from review_intel.insights.advertisement import AdvertisementGenerator
from review_intel.insights.complaints import ComplaintPrioritizer
from review_intel.interfaces import SentimentModel
from review_intel.preprocessing.preprocessor import ReviewPreprocessor
from review_intel.schemas import (
    AuthenticityLabel,
    IntelligenceReport,
    ReportSummary,
    ReviewAnalysis,
    ReviewInput,
    Sentiment,
    SentimentScore,
    VisualFindings,
)

logger = logging.getLogger(__name__)


class ReviewIntelligencePipeline:
    def __init__(
        self,
        *,
        preprocessor: ReviewPreprocessor,
        extractor: FeatureExtractor,
        fusion: MultimodalFusion,
        sentiment: SentimentModel,
        aspects: AspectSentimentAnalyzer,
        authenticity: AuthenticityAnalyzer,
        advertiser: AdvertisementGenerator,
        prioritizer: ComplaintPrioritizer,
        visual: VisualDefectInspector | None = None,
    ) -> None:
        self._preprocessor = preprocessor
        self._extractor = extractor
        self._fusion = fusion
        self._sentiment = sentiment
        self._aspects = aspects
        self._authenticity = authenticity
        self._advertiser = advertiser
        self._prioritizer = prioritizer
        self._visual = visual

    def run(self, reviews: Sequence[ReviewInput]) -> IntelligenceReport:
        if not reviews:
            return IntelligenceReport()
        logger.info("Analyzing %d reviews", len(reviews))

        prepared = [self._preprocessor.prepare(review) for review in reviews]
        features = self._extractor.extract(prepared)
        fused = [self._fusion.fuse(feature) for feature in features]
        sentiments = self._predict_sentiment([item.full_text for item in prepared])
        aspects = self._aspects.analyze_many([item.sentences for item in prepared])
        authenticity = self._authenticity.analyze(
            [
                AuthenticityContext(
                    text=item.full_text,
                    product_id=item.source.product_id,
                    reviewer_id=item.source.reviewer_id,
                    rating=item.source.rating,
                    polarity=sentiment.polarity,
                    embedding=feature.language,
                    consistency=representation.consistency,
                    fused_vector=representation.vector,
                )
                for item, feature, representation, sentiment in zip(
                    prepared, features, fused, sentiments, strict=True
                )
            ]
        )

        analyses = [
            ReviewAnalysis(
                review_id=item.review_id,
                product_id=item.source.product_id,
                rating=item.source.rating,
                text=item.text,
                transcript=item.transcript,
                sentiment=sentiment,
                aspects=review_aspects,
                authenticity=verdict,
                consistency=representation.consistency,
                visual=self._inspect(feature),
            )
            for item, feature, representation, sentiment, review_aspects, verdict in zip(
                prepared, features, fused, sentiments, aspects, authenticity, strict=True
            )
        ]
        return self._compile_report(analyses)

    def _predict_sentiment(self, texts: Sequence[str]) -> list[SentimentScore]:
        scores = [SentimentScore.neutral() for _ in texts]
        indices = [index for index, text in enumerate(texts) if text.strip()]
        if indices:
            predictions = self._sentiment.predict([texts[index] for index in indices])
            for index, score in zip(indices, predictions, strict=True):
                scores[index] = score
        return scores

    def _inspect(self, features: ModalityFeatures) -> VisualFindings | None:
        if self._visual is None or features.image is None:
            return None
        return self._visual.inspect(features.image)

    def _compile_report(self, analyses: list[ReviewAnalysis]) -> IntelligenceReport:
        genuine = [analysis for analysis in analyses if analysis.authenticity.is_genuine]
        by_product: dict[str, list[ReviewAnalysis]] = defaultdict(list)
        for analysis in genuine:
            by_product[analysis.product_id].append(analysis)

        advertisements = []
        for product_id in sorted(by_product):
            advertisement = self._advertiser.generate(product_id, by_product[product_id])
            if advertisement is not None:
                advertisements.append(advertisement)

        report = IntelligenceReport(
            summary=build_summary(analyses),
            reviews=analyses,
            advertisements=advertisements,
            complaints=self._prioritizer.prioritize(genuine),
        )
        logger.info(
            "Report ready: %d genuine, %d advertisements, %d complaint issues",
            report.summary.genuine,
            len(report.advertisements),
            len(report.complaints),
        )
        return report


def build_summary(analyses: Sequence[ReviewAnalysis]) -> ReportSummary:
    labels = Counter(analysis.authenticity.label for analysis in analyses)
    genuine = [analysis for analysis in analyses if analysis.authenticity.is_genuine]
    sentiments = Counter(analysis.sentiment.label for analysis in genuine)
    aspect_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for analysis in genuine:
        for aspect in analysis.aspects:
            aspect_counts[aspect.aspect][aspect.sentiment.value] += 1
    return ReportSummary(
        total_reviews=len(analyses),
        genuine=labels[AuthenticityLabel.GENUINE],
        fake=labels[AuthenticityLabel.FAKE],
        ai_generated=labels[AuthenticityLabel.AI_GENERATED],
        sentiment_distribution={sentiment.value: sentiments[sentiment] for sentiment in Sentiment},
        aspect_distribution={
            aspect: dict(counts) for aspect, counts in sorted(aspect_counts.items())
        },
    )
