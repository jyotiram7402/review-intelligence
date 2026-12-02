import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from review_intel.schemas import IntelligenceReport, ReviewInput

REVIEW_FIELDS = (
    "review_id",
    "product_id",
    "text",
    "audio_path",
    "image_path",
    "rating",
    "reviewer_id",
)
MEDIA_FIELDS = ("audio_path", "image_path")


def record_to_review(record: Mapping[str, Any], base_dir: Path) -> ReviewInput:
    data: dict[str, Any] = {}
    for field in REVIEW_FIELDS:
        value = record.get(field)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        text = str(value).strip()
        if text:
            data[field] = text
    for field in MEDIA_FIELDS:
        if field in data and not Path(data[field]).is_absolute():
            data[field] = str((base_dir / data[field]).resolve())
    return ReviewInput.model_validate(data)


def load_records(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")
    suffix = source.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(source, dtype=str, keep_default_na=False)
        return frame.to_dict(orient="records")
    if suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else payload.get("reviews", [])
    if suffix == ".jsonl":
        lines = source.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
    raise ValueError(f"Unsupported input format: {suffix}")


def load_reviews(path: str | Path) -> list[ReviewInput]:
    source = Path(path)
    base_dir = source.resolve().parent
    return [record_to_review(record, base_dir) for record in load_records(source)]


def write_report(report: IntelligenceReport, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return target
