import json
from pathlib import Path

import pytest

from review_intel.data_io import load_reviews, record_to_review, write_report
from review_intel.schemas import AuthenticityLabel, IntelligenceReport, ReviewInput

SAMPLE_DATA = Path(__file__).resolve().parents[1] / "data" / "samples" / "reviews.csv"


@pytest.fixture
def sample_report(lite_pipeline) -> IntelligenceReport:
    return lite_pipeline.run(load_reviews(SAMPLE_DATA))


def labels(report: IntelligenceReport) -> dict[str, AuthenticityLabel]:
    return {review.review_id: review.authenticity.label for review in report.reviews}


def test_sample_dataset_loads():
    reviews = load_reviews(SAMPLE_DATA)
    assert len(reviews) == 18
    assert reviews[0].rating == 5.0
    assert reviews[0].audio_path is None


def test_record_to_review_resolves_media_paths(tmp_path):
    review = record_to_review(
        {"review_id": "r1", "text": "ok", "image_path": "img/a.png", "rating": ""}, tmp_path
    )
    assert Path(review.image_path) == (tmp_path / "img" / "a.png").resolve()
    assert review.rating is None


def test_load_reviews_from_json(tmp_path):
    path = tmp_path / "reviews.json"
    path.write_text(json.dumps([{"review_id": "r1", "text": "Nice", "rating": 4}]))
    assert load_reviews(path)[0].rating == 4.0


def test_pipeline_flags_inauthentic_reviews(sample_report):
    verdicts = labels(sample_report)
    assert verdicts["R005"] == AuthenticityLabel.FAKE
    assert verdicts["R006"] == AuthenticityLabel.FAKE
    assert verdicts["R007"] == AuthenticityLabel.FAKE
    assert verdicts["R010"] == AuthenticityLabel.AI_GENERATED
    assert verdicts["R001"] == AuthenticityLabel.GENUINE
    assert sample_report.summary.total_reviews == 18
    assert sample_report.summary.fake >= 3
    assert sample_report.summary.ai_generated >= 1


def test_pipeline_routes_reviews(sample_report):
    products = {ad.product_id for ad in sample_report.advertisements}
    assert products == {"EARBUDS-Z2", "SMARTWATCH-X1"}

    top = sample_report.complaints[0]
    assert top.product_id == "SMARTWATCH-X1"
    assert top.aspect == "battery"
    assert "overheating" in top.critical_terms

    severities = [issue.severity_score for issue in sample_report.complaints]
    assert severities == sorted(severities, reverse=True)

    flagged = {"R005", "R006", "R007", "R010"}
    complaint_reviews = {rid for issue in sample_report.complaints for rid in issue.review_ids}
    assert not flagged & complaint_reviews


def test_pipeline_handles_empty_input(lite_pipeline):
    report = lite_pipeline.run([])
    assert report.summary.total_reviews == 0
    assert report.reviews == []


def test_pipeline_handles_image_only_review(lite_pipeline, tmp_path):
    report = lite_pipeline.run(
        [ReviewInput(review_id="img", image_path=str(tmp_path / "missing.png"))]
    )
    assert report.reviews[0].sentiment.polarity == 0.0
    assert report.reviews[0].aspects == []


def test_write_report_round_trip(sample_report, tmp_path):
    target = write_report(sample_report, tmp_path / "out" / "report.json")
    restored = IntelligenceReport.model_validate_json(target.read_text(encoding="utf-8"))
    assert restored.summary == sample_report.summary
