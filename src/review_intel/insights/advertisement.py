from collections import Counter
from collections.abc import Mapping, Sequence

from review_intel import catalog
from review_intel.interfaces import TextGenerator
from review_intel.preprocessing.text import split_sentences
from review_intel.schemas import AdvertisementContent, ReviewAnalysis, Sentiment


def human_join(items: Sequence[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return f"{', '.join(items[:-1])} and {items[-1]}"


class AdvertisementGenerator:
    def __init__(
        self,
        generator: TextGenerator | None = None,
        benefit_phrases: Mapping[str, str] = catalog.BENEFIT_PHRASES,
        max_highlights: int = 4,
        max_testimonials: int = 3,
        testimonial_word_range: tuple[int, int] = (4, 35),
    ) -> None:
        self._generator = generator
        self._benefit_phrases = dict(benefit_phrases)
        self._max_highlights = max_highlights
        self._max_testimonials = max_testimonials
        self._testimonial_word_range = testimonial_word_range

    def generate(
        self, product_id: str, analyses: Sequence[ReviewAnalysis]
    ) -> AdvertisementContent | None:
        supporters = [a for a in analyses if a.sentiment.label == Sentiment.POSITIVE]
        if not supporters:
            return None

        benefits = self._rank_benefits(supporters)
        phrases = [self.phrase(aspect) for aspect, _ in benefits]
        testimonials = self._select_testimonials(supporters)
        return AdvertisementContent(
            product_id=product_id,
            headline=self._headline(phrases),
            tagline=self._tagline(supporters),
            body=self._body(product_id, phrases, testimonials),
            highlights=[
                f"{self.phrase(aspect)} - praised by {count} customer{'s' if count > 1 else ''}"
                for aspect, count in benefits
            ],
            testimonials=testimonials,
            supporting_reviews=len(supporters),
        )

    def phrase(self, aspect: str) -> str:
        return self._benefit_phrases.get(aspect, aspect.replace("_", " ").capitalize())

    def _rank_benefits(self, supporters: Sequence[ReviewAnalysis]) -> list[tuple[str, int]]:
        counter: Counter[str] = Counter()
        for analysis in supporters:
            counter.update({aspect.aspect for aspect in analysis.aspects_with(Sentiment.POSITIVE)})
        return counter.most_common(self._max_highlights)

    def _select_testimonials(self, supporters: Sequence[ReviewAnalysis]) -> list[str]:
        low, high = self._testimonial_word_range
        ranked = sorted(supporters, key=lambda analysis: analysis.sentiment.polarity, reverse=True)
        selected: list[str] = []
        for analysis in ranked:
            evidence = [a.evidence for a in analysis.aspects_with(Sentiment.POSITIVE)]
            candidates = evidence or split_sentences(analysis.content)[:1]
            for sentence in candidates:
                if low <= len(sentence.split()) <= high and sentence not in selected:
                    selected.append(sentence)
                    break
            if len(selected) == self._max_testimonials:
                break
        return selected

    @staticmethod
    def _headline(phrases: Sequence[str]) -> str:
        if not phrases:
            return "Loved by Real Customers"
        return f"{phrases[0]}, Backed by Real Customers"

    @staticmethod
    def _tagline(supporters: Sequence[ReviewAnalysis]) -> str:
        ratings = [a.rating for a in supporters if a.rating is not None]
        count = len(supporters)
        noun = "reviewer" if count == 1 else "reviewers"
        if ratings:
            return f"Rated {sum(ratings) / len(ratings):.1f}/5 by {count} verified {noun}."
        return f"Trusted by {count} verified {noun}."

    def _body(self, product_id: str, phrases: Sequence[str], testimonials: Sequence[str]) -> str:
        if self._generator is not None:
            generated = self._generator.generate(self._prompt(product_id, phrases, testimonials))
            if generated:
                return generated
        return self._template_body(phrases, testimonials)

    @staticmethod
    def _prompt(product_id: str, phrases: Sequence[str], testimonials: Sequence[str]) -> str:
        lines = [
            "Write a persuasive two-sentence advertisement using only genuine customer feedback.",
            f"Product: {product_id}",
            f"What customers love: {', '.join(phrases) or 'overall experience'}",
        ]
        if testimonials:
            lines.append(f"Customer quote: {testimonials[0]}")
        lines.append("Advertisement:")
        return "\n".join(lines)

    @staticmethod
    def _template_body(phrases: Sequence[str], testimonials: Sequence[str]) -> str:
        if phrases:
            lowered = [phrase[0].lower() + phrase[1:] for phrase in phrases]
            opening = f"Customers keep coming back for {human_join(lowered)}."
        else:
            opening = "Customers love the overall experience."
        quote = f' As one reviewer put it: "{testimonials[0]}"' if testimonials else ""
        return f"{opening}{quote} Experience the difference today."
