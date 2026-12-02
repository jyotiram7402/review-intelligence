import pandas as pd

from review_intel.schemas import IntelligenceReport

PRIORITY_ORDER = ["critical", "high", "medium", "low"]


def reviews_frame(report: IntelligenceReport) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "review_id": review.review_id,
                "product_id": review.product_id,
                "rating": review.rating,
                "sentiment": review.sentiment.label.value,
                "polarity": review.sentiment.polarity,
                "authenticity": review.authenticity.label.value,
                "ai_probability": review.authenticity.ai_probability,
                "fake_probability": review.authenticity.fake_probability,
                "consistency": review.consistency.score,
                "aspects": ", ".join(
                    f"{aspect.aspect} ({aspect.sentiment.value})" for aspect in review.aspects
                ),
                "text": review.content,
            }
            for review in report.reviews
        ]
    )


def complaints_frame(report: IntelligenceReport) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "priority": issue.priority.value,
                "product_id": issue.product_id,
                "aspect": issue.aspect,
                "grievances": issue.grievance_count,
                "severity": issue.severity_score,
                "intensity": issue.intensity,
                "verified": issue.verified_count,
                "critical_terms": ", ".join(issue.critical_terms),
            }
            for issue in report.complaints
        ]
    )


def aspect_frame(report: IntelligenceReport) -> pd.DataFrame:
    rows = [
        {"aspect": aspect, "sentiment": sentiment, "mentions": count}
        for aspect, counts in report.summary.aspect_distribution.items()
        for sentiment, count in counts.items()
    ]
    return pd.DataFrame(rows, columns=["aspect", "sentiment", "mentions"])


def authenticity_frame(report: IntelligenceReport) -> pd.DataFrame:
    summary = report.summary
    return pd.DataFrame(
        {
            "label": ["genuine", "fake", "ai_generated"],
            "reviews": [summary.genuine, summary.fake, summary.ai_generated],
        }
    )
