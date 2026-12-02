import pytest
from fastapi.testclient import TestClient

from review_intel.api.app import create_app


@pytest.fixture
def client(lite_pipeline) -> TestClient:
    return TestClient(create_app(pipeline=lite_pipeline))


def test_health_reports_ready(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_reports_starting_without_pipeline():
    response = TestClient(create_app()).get("/health")
    assert response.json()["status"] == "starting"


def test_analyze_endpoint_returns_report(client):
    payload = {
        "reviews": [
            {"review_id": "a", "text": "Battery died in an hour, awful.", "rating": 1},
            {"review_id": "b", "text": "Great sound quality, love it!", "rating": 5},
        ]
    }
    response = client.post("/v1/reviews/analyze", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["total_reviews"] == 2
    assert {review["review_id"] for review in body["reviews"]} == {"a", "b"}


def test_analyze_rejects_empty_batch(client):
    assert client.post("/v1/reviews/analyze", json={"reviews": []}).status_code == 422


def test_upload_text_only_review(client):
    response = client.post(
        "/v1/reviews/upload",
        data={"review_id": "u1", "text": "The charger stopped working, terrible.", "rating": "2"},
    )
    assert response.status_code == 200
    assert response.json()["reviews"][0]["review_id"] == "u1"


def test_upload_rejects_unsupported_media(client):
    response = client.post(
        "/v1/reviews/upload",
        data={"review_id": "u2", "text": "See attachment"},
        files={"image": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415


def test_upload_requires_content(client):
    response = client.post("/v1/reviews/upload", data={"review_id": "u3"})
    assert response.status_code == 422
