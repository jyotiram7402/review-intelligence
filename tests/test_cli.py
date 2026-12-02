import json
from pathlib import Path

import pytest

from review_intel.cli import build_parser, main

SAMPLE_DATA = Path(__file__).resolve().parents[1] / "data" / "samples" / "reviews.csv"
LITE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "lite.yaml"


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_analyze_command_writes_report(tmp_path, capsys):
    output = tmp_path / "report.json"
    exit_code = main(["--config", str(LITE_CONFIG), "analyze", str(SAMPLE_DATA), "-o", str(output)])

    assert exit_code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["summary"]["total_reviews"] == 18
    assert "Report written to" in capsys.readouterr().out
