from review_intel.analysis.aspects import (
    AspectExtractor,
    AspectSentimentAnalyzer,
    SentenceAspectPolarityModel,
)
from review_intel.analysis.sentiment import LexiconSentimentModel, to_sentiment_score
from review_intel.catalog import ASPECT_LEXICON
from review_intel.schemas import Sentiment, SentimentScore


class CountingSentimentModel:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def predict(self, texts):
        self.batches.append(list(texts))
        score = SentimentScore(label=Sentiment.NEGATIVE, confidence=0.8, polarity=-0.8)
        return [score for _ in texts]


def test_to_sentiment_score_supports_aliases():
    score = to_sentiment_score(
        [
            {"label": "LABEL_0", "score": 0.1},
            {"label": "LABEL_1", "score": 0.2},
            {"label": "LABEL_2", "score": 0.7},
        ]
    )
    assert score.label == Sentiment.POSITIVE
    assert score.confidence == 0.7
    assert score.polarity == 0.6


def test_to_sentiment_score_ignores_unknown_labels():
    assert to_sentiment_score([{"label": "spam", "score": 1.0}]).label == Sentiment.NEUTRAL


def test_lexicon_sentiment_polarity():
    positive, negative = LexiconSentimentModel().predict(
        ["I absolutely love this, it is great", "Terrible product, awful experience"]
    )
    assert positive.label == Sentiment.POSITIVE and positive.polarity > 0
    assert negative.label == Sentiment.NEGATIVE and negative.polarity < 0


def test_extractor_maps_sentences_to_aspects():
    extractor = AspectExtractor(ASPECT_LEXICON)
    pairs = extractor.extract(["The battery drains overnight.", "Courier was late."])
    assert ("battery", "The battery drains overnight.") in pairs
    assert ("delivery", "Courier was late.") in pairs


def test_aspect_analyzer_separates_opinions():
    analyzer = AspectSentimentAnalyzer(
        AspectExtractor(ASPECT_LEXICON),
        SentenceAspectPolarityModel(LexiconSentimentModel()),
    )
    aspects = {
        item.aspect: item
        for item in analyzer.analyze(
            ["The battery is terrible and dies in an hour.", "Delivery was quick and great."]
        )
    }
    assert aspects["battery"].sentiment == Sentiment.NEGATIVE
    assert aspects["delivery"].sentiment == Sentiment.POSITIVE
    assert aspects["battery"].evidence == "The battery is terrible and dies in an hour."


def test_sentence_polarity_model_scores_each_sentence_once():
    model = CountingSentimentModel()
    scores = SentenceAspectPolarityModel(model).predict(
        [("battery", "Hot battery."), ("safety", "Hot battery."), ("price", "Too pricey.")]
    )
    assert len(scores) == 3
    assert model.batches == [["Hot battery.", "Too pricey."]]


def test_analyze_many_keeps_document_order():
    analyzer = AspectSentimentAnalyzer(
        AspectExtractor(ASPECT_LEXICON),
        SentenceAspectPolarityModel(CountingSentimentModel()),
    )
    results = analyzer.analyze_many([["No aspects here."], ["The charger failed."]])
    assert results[0] == []
    assert [item.aspect for item in results[1]] == ["battery"]
