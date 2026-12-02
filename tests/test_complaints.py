from review_intel.insights.complaints import ComplaintPrioritizer
from review_intel.insights.recommendations import MeasureAdvisor
from review_intel.schemas import PriorityLevel, Sentiment, VisualFindings

NEG = Sentiment.NEGATIVE


def battery_complaint(analysis_factory, review_id, evidence, **kwargs):
    return analysis_factory(
        review_id,
        text=evidence,
        sentiment=NEG,
        polarity=-0.8,
        aspects=[("battery", NEG, -0.8, evidence)],
        **kwargs,
    )


def test_frequent_safety_issue_ranks_first(analysis_factory):
    analyses = [
        battery_complaint(analysis_factory, "r1", "Battery is overheating while charging."),
        battery_complaint(analysis_factory, "r2", "Battery got hot and I smelled smoke."),
        battery_complaint(analysis_factory, "r3", "Battery drains in five hours."),
        analysis_factory(
            "r4",
            text="Delivery was late.",
            sentiment=NEG,
            polarity=-0.3,
            aspects=[("delivery", NEG, -0.3, "Delivery was late.")],
        ),
    ]
    issues = ComplaintPrioritizer().prioritize(analyses)

    assert [issue.aspect for issue in issues] == ["battery", "delivery"]
    battery = issues[0]
    assert battery.grievance_count == 3
    assert battery.critical_terms == ["overheating", "smoke"]
    assert battery.priority in {PriorityLevel.CRITICAL, PriorityLevel.HIGH}
    assert any("safety investigation" in measure for measure in battery.recommended_measures)
    assert battery.review_ids == ["r1", "r2", "r3"]
    assert len(battery.sample_complaints) == 3
    assert issues[1].priority in {PriorityLevel.LOW, PriorityLevel.MEDIUM}


def test_negative_review_without_aspects_is_grouped_as_general(analysis_factory):
    analysis = analysis_factory("r1", text="Just disappointing.", sentiment=NEG, polarity=-0.6)
    issues = ComplaintPrioritizer().prioritize([analysis])
    assert issues[0].aspect == "general"
    assert issues[0].sample_complaints == ["Just disappointing."]


def test_positive_reviews_produce_no_complaints(analysis_factory):
    analysis = analysis_factory("r1", text="Love it", sentiment=Sentiment.POSITIVE, polarity=0.8)
    assert ComplaintPrioritizer().prioritize([analysis]) == []


def test_visual_evidence_verifies_complaint(analysis_factory):
    damaged = VisualFindings(defect_probability=0.9, top_finding="a photo of a broken product")
    analysis = battery_complaint(analysis_factory, "r1", "Charger cracked.", visual=damaged)
    issue = ComplaintPrioritizer().prioritize([analysis])[0]
    assert issue.verified_count == 1


def test_complaints_are_grouped_per_product(analysis_factory):
    analyses = [
        battery_complaint(analysis_factory, "r1", "Battery dies.", product_id="A"),
        battery_complaint(analysis_factory, "r2", "Battery dies.", product_id="B"),
    ]
    issues = ComplaintPrioritizer().prioritize(analyses)
    assert sorted(issue.product_id for issue in issues) == ["A", "B"]


def test_measure_advisor_escalates_and_deduplicates():
    advisor = MeasureAdvisor({"battery": ["Test cells"], "safety": ["Recall"], "general": ["Call"]})
    critical = advisor.recommend("battery", PriorityLevel.CRITICAL, critical=True)
    assert critical[0].startswith("Escalate")
    assert critical[1:] == ["Test cells", "Recall"]
    assert advisor.recommend("unknown", PriorityLevel.LOW) == ["Call"]
