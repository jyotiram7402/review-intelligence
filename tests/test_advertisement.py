from review_intel.insights.advertisement import AdvertisementGenerator, human_join
from review_intel.schemas import Sentiment

POS = Sentiment.POSITIVE


class RecordingGenerator:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


def supporters(analysis_factory):
    return [
        analysis_factory(
            "r1",
            text="Solid build. Battery lasts all week.",
            sentiment=POS,
            polarity=0.9,
            rating=5,
            aspects=[
                ("quality", POS, 0.6, "Solid build and premium quality finish."),
                ("battery", POS, 0.8, "Battery lasts all week without trouble."),
            ],
        ),
        analysis_factory(
            "r2",
            text="Premium material and great value.",
            sentiment=POS,
            polarity=0.7,
            rating=4,
            aspects=[("quality", POS, 0.7, "Premium material and it feels great.")],
        ),
    ]


def test_human_join():
    assert human_join([]) == ""
    assert human_join(["a"]) == "a"
    assert human_join(["a", "b", "c"]) == "a, b and c"


def test_template_advertisement(analysis_factory):
    ad = AdvertisementGenerator().generate("WATCH", supporters(analysis_factory))

    assert ad.headline == "Premium build quality, Backed by Real Customers"
    assert ad.tagline == "Rated 4.5/5 by 2 verified reviewers."
    assert ad.highlights[0] == "Premium build quality - praised by 2 customers"
    assert ad.highlights[1] == "Long-lasting battery life - praised by 1 customer"
    assert ad.testimonials[0] == "Solid build and premium quality finish."
    assert "premium build quality and long-lasting battery life" in ad.body
    assert ad.supporting_reviews == 2


def test_generator_output_is_used_for_body(analysis_factory):
    generator = RecordingGenerator("Built to impress. Order yours now.")
    ad = AdvertisementGenerator(generator=generator).generate("WATCH", supporters(analysis_factory))

    assert ad.body == "Built to impress. Order yours now."
    assert "Premium build quality" in generator.prompts[0]


def test_empty_generator_output_falls_back(analysis_factory):
    ad = AdvertisementGenerator(generator=RecordingGenerator("")).generate(
        "WATCH", supporters(analysis_factory)
    )
    assert ad.body.startswith("Customers keep coming back for")


def test_no_positive_reviews_returns_none(analysis_factory):
    negative = analysis_factory("r3", text="Bad", sentiment=Sentiment.NEGATIVE, polarity=-0.8)
    assert AdvertisementGenerator().generate("WATCH", [negative]) is None
