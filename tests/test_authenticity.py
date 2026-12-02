import numpy as np
import pytest

from review_intel.analysis.ai_detection import AIGeneratedTextDetector, StylometricProfiler
from review_intel.analysis.authenticity import AuthenticityAnalyzer
from review_intel.analysis.context import AuthenticityContext
from review_intel.analysis.fake_detection import FakeReviewDetector
from review_intel.analysis.visual import VisualDefectInspector
from review_intel.config import AuthenticitySettings
from review_intel.features.text_encoder import HashingTextEncoder
from review_intel.schemas import AuthenticityLabel, ConsistencyReport

AI_STYLE_REVIEW = (
    "This product is a game-changer for my daily routine. "
    "The sleek design blends seamlessly with any modern space. "
    "Furthermore, the battery life is truly a testament to quality engineering. "
    "Overall, it delivers unparalleled performance at every single step. "
    "In conclusion, I highly recommend this top-notch device to everyone."
)


class StubAIModel:
    def __init__(self, score: float) -> None:
        self.score = score

    def predict(self, texts):
        return [self.score for _ in texts]


class StubHead:
    def predict_proba(self, vectors):
        return np.tile(np.array([0.0, 1.0, 0.0]), (len(vectors), 1))


class StubVisionEncoder:
    dimension = 3

    def encode_images(self, images):
        raise NotImplementedError

    def encode_texts(self, texts):
        return np.eye(3, dtype=np.float32)[: len(texts)]


def make_contexts(texts, **overrides):
    embeddings = HashingTextEncoder().encode(texts)
    return [
        AuthenticityContext(
            text=text,
            product_id="P1",
            reviewer_id=f"U{index}",
            embedding=embedding,
            **overrides,
        )
        for index, (text, embedding) in enumerate(zip(texts, embeddings, strict=True))
    ]


@pytest.fixture
def analyzer():
    settings = AuthenticitySettings()
    return AuthenticityAnalyzer(
        AIGeneratedTextDetector(model=None, profiler=StylometricProfiler()),
        FakeReviewDetector(settings),
        settings,
    )


def test_duplicate_reviews_are_flagged_fake(analyzer):
    copied = "the strap snapped on day three and the seller would not reply, so annoyed"
    contexts = make_contexts([copied, copied, "screen is bright but the charger cable feels thin"])
    first, second, unique = analyzer.analyze(contexts)

    assert first.label == AuthenticityLabel.FAKE
    assert second.label == AuthenticityLabel.FAKE
    assert unique.label == AuthenticityLabel.GENUINE
    assert first.signals["fake_duplicate"] == 1.0


def test_rating_text_mismatch_is_flagged(analyzer):
    contexts = make_contexts(["awful, it broke on the first day"], rating=5.0, polarity=-0.9)
    result = analyzer.analyze(contexts)[0]
    assert result.signals["fake_rating_mismatch"] == 1.0
    assert result.label == AuthenticityLabel.FAKE


def test_promotional_spam_is_flagged(analyzer):
    contexts = make_contexts(["BEST PRODUCT EVER!!! BUY NOW and use my code SAVE50!!!"])
    result = analyzer.analyze(contexts)[0]
    assert result.signals["fake_promotional"] == 1.0
    assert result.label == AuthenticityLabel.FAKE


def test_cross_modal_conflict_raises_fake_probability(analyzer):
    consistent = make_contexts(["sound is fine for the price"])
    conflicting = make_contexts(
        ["sound is fine for the price"], consistency=ConsistencyReport(score=0.0, consistent=False)
    )
    baseline = analyzer.analyze(consistent)[0].fake_probability
    assert analyzer.analyze(conflicting)[0].fake_probability > baseline


def test_template_heavy_text_is_flagged_as_ai(analyzer):
    result = analyzer.analyze(make_contexts([AI_STYLE_REVIEW]))[0]
    assert result.label == AuthenticityLabel.AI_GENERATED
    assert result.ai_probability >= 0.7


def test_casual_human_text_is_not_ai():
    detector = AIGeneratedTextDetector(model=None)
    probability, signals = detector.score(["lol the case broke in a week, kinda sad tbh"])[0]
    assert probability < 0.3
    assert signals["ai_informality"] == 1.0


def test_model_score_is_blended():
    detector = AIGeneratedTextDetector(model=StubAIModel(1.0), model_weight=0.7)
    probability, signals = detector.score(["short note"])[0]
    assert signals["ai_model"] == 1.0
    assert probability >= 0.7
    assert detector.score([""])[0] == (0.0, {})


def test_trained_head_is_blended():
    settings = AuthenticitySettings(head_weight=1.0)
    analyzer = AuthenticityAnalyzer(
        AIGeneratedTextDetector(), FakeReviewDetector(settings), settings, head=StubHead()
    )
    context = make_contexts(["ordinary honest review"])[0]
    context.fused_vector = np.zeros(4, dtype=np.float32)
    result = analyzer.analyze([context])[0]
    assert result.fake_probability == 1.0
    assert result.label == AuthenticityLabel.FAKE


def test_visual_inspector_detects_defect():
    inspector = VisualDefectInspector(
        StubVisionEncoder(),
        defect_prompts=("broken", "leaking"),
        reference_prompt="perfect",
    )
    damaged = inspector.inspect(np.array([0.0, 1.0, 0.0]))
    intact = inspector.inspect(np.array([1.0, 0.0, 0.0]))

    assert damaged.defect_probability > 0.99
    assert damaged.top_finding == "broken"
    assert intact.defect_probability < 0.01
    assert intact.top_finding is None
