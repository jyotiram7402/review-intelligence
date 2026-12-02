import logging
from dataclasses import dataclass

from review_intel.analysis.ai_detection import (
    AIGeneratedTextDetector,
    StylometricProfiler,
    TransformerAIDetector,
)
from review_intel.analysis.aspects import (
    AspectExtractor,
    AspectSentimentAnalyzer,
    SentenceAspectPolarityModel,
    TransformerAspectPolarityModel,
)
from review_intel.analysis.authenticity import AuthenticityAnalyzer
from review_intel.analysis.fake_detection import FakeReviewDetector
from review_intel.analysis.sentiment import LexiconSentimentModel, TransformerSentimentModel
from review_intel.analysis.visual import VisualDefectInspector
from review_intel.config import Settings, load_settings
from review_intel.features.extractor import FeatureExtractor
from review_intel.features.speech import Wav2VecAudioEncoder, WhisperTranscriber
from review_intel.features.text_encoder import HashingTextEncoder, RobertaTextEncoder
from review_intel.features.vision import ClipEncoder
from review_intel.fusion.consistency import CrossModalConsistencyChecker
from review_intel.fusion.fusion import FusionLayout, MultimodalFusion
from review_intel.fusion.network import AuthenticityHead
from review_intel.insights.advertisement import AdvertisementGenerator
from review_intel.insights.complaints import ComplaintPrioritizer
from review_intel.insights.generation import Text2TextGenerator
from review_intel.insights.recommendations import MeasureAdvisor
from review_intel.interfaces import VisionLanguageEncoder
from review_intel.pipeline import ReviewIntelligencePipeline
from review_intel.preprocessing.preprocessor import ReviewPreprocessor

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FeatureStack:
    preprocessor: ReviewPreprocessor
    extractor: FeatureExtractor
    fusion: MultimodalFusion
    vision_encoder: VisionLanguageEncoder | None = None

    @property
    def layout(self) -> FusionLayout:
        return self.fusion.layout


def build_feature_stack(settings: Settings) -> FeatureStack:
    models = settings.models
    transformer = models.backend == "transformer"
    use_audio = transformer and models.enable_audio
    use_vision = transformer and models.enable_vision

    if transformer:
        text_encoder = RobertaTextEncoder(models.text_encoder, models.device, models.batch_size)
    else:
        text_encoder = HashingTextEncoder()
    language = settings.preprocessing.language
    transcriber = (
        WhisperTranscriber(models.speech_recognition, models.device, language)
        if use_audio
        else None
    )
    audio_encoder = Wav2VecAudioEncoder(models.speech_encoder, models.device) if use_audio else None
    vision_encoder = ClipEncoder(models.vision_language, models.device) if use_vision else None

    extractor = FeatureExtractor(
        text_encoder,
        audio_encoder,
        vision_encoder,
        sample_rate=settings.preprocessing.sample_rate,
    )
    layout = FusionLayout(
        text_dim=extractor.text_dimension,
        audio_dim=extractor.audio_dimension or settings.fusion.default_audio_dim,
        image_dim=extractor.image_dimension or settings.fusion.default_image_dim,
    )
    return FeatureStack(
        preprocessor=ReviewPreprocessor(settings.preprocessing, transcriber),
        extractor=extractor,
        fusion=MultimodalFusion(layout, CrossModalConsistencyChecker(settings.fusion)),
        vision_encoder=vision_encoder,
    )


def build_pipeline(settings: Settings | None = None) -> ReviewIntelligencePipeline:
    settings = settings or load_settings()
    models = settings.models
    transformer = models.backend == "transformer"
    logger.info("Building review intelligence pipeline with %s backend", models.backend)

    stack = build_feature_stack(settings)

    if transformer:
        sentiment = TransformerSentimentModel(models.sentiment, models.device, models.batch_size)
        polarity = TransformerAspectPolarityModel(
            models.aspect_sentiment, models.device, models.batch_size
        )
        ai_model = TransformerAIDetector(models.ai_detector, models.device, models.batch_size)
    else:
        sentiment = LexiconSentimentModel()
        polarity = SentenceAspectPolarityModel(sentiment)
        ai_model = None

    generator = (
        Text2TextGenerator(models.generator, models.device)
        if transformer and models.generator
        else None
    )
    visual = (
        VisualDefectInspector(stack.vision_encoder, settings.defect_prompts)
        if stack.vision_encoder is not None
        else None
    )

    return ReviewIntelligencePipeline(
        preprocessor=stack.preprocessor,
        extractor=stack.extractor,
        fusion=stack.fusion,
        sentiment=sentiment,
        aspects=AspectSentimentAnalyzer(AspectExtractor(settings.aspects), polarity),
        authenticity=AuthenticityAnalyzer(
            AIGeneratedTextDetector(
                ai_model, StylometricProfiler(), settings.authenticity.ai_model_weight
            ),
            FakeReviewDetector(settings.authenticity),
            settings.authenticity,
            head=load_authenticity_head(settings, stack.layout),
        ),
        advertiser=AdvertisementGenerator(generator),
        prioritizer=ComplaintPrioritizer(
            settings.priority, MeasureAdvisor(settings.measures), settings.critical_terms
        ),
        visual=visual,
    )


def load_authenticity_head(settings: Settings, layout: FusionLayout) -> AuthenticityHead | None:
    path = settings.models.authenticity_head
    if not path:
        return None
    head = AuthenticityHead.from_checkpoint(path, settings.models.device)
    if head.layout != layout:
        raise ValueError(
            f"Authenticity head at {path} expects layout {head.layout}, pipeline produces {layout}"
        )
    logger.info("Loaded trained authenticity head from %s", path)
    return head
