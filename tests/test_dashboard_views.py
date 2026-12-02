from review_intel.dashboard.views import (
    aspect_frame,
    authenticity_frame,
    complaints_frame,
    reviews_frame,
)
from review_intel.schemas import IntelligenceReport, ReviewInput


def test_frames_from_report(lite_pipeline):
    report = lite_pipeline.run(
        [
            ReviewInput(review_id="a", text="Awful battery, it keeps overheating.", rating=1),
            ReviewInput(review_id="b", text="Great price and lovely design.", rating=5),
        ]
    )
    assert list(reviews_frame(report)["review_id"]) == ["a", "b"]
    assert not complaints_frame(report).empty
    assert set(aspect_frame(report).columns) == {"aspect", "sentiment", "mentions"}
    assert authenticity_frame(report)["reviews"].sum() == 2


def test_frames_handle_empty_report():
    report = IntelligenceReport()
    assert reviews_frame(report).empty
    assert complaints_frame(report).empty
    assert aspect_frame(report).empty
