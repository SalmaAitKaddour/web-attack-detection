"""Tests du dashboard HTML de monitoring (monitoring/dashboard.py)."""
from __future__ import annotations

import json
from pathlib import Path

from monitoring import dashboard


def _write_log(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def _sample_records() -> list[dict]:
    return [
        {
            "timestamp": "2026-12-20T10:00:00+00:00",
            "score": 0.08,
            "label": 0,
            "latency_ms": 2.1,
            "threshold": 0.5920564865853702,
            "method": "get",
            "input_mode": "raw",
            "model_sha256": "B" * 64,
        },
        {
            "timestamp": "2026-12-20T10:01:00+00:00",
            "score": 0.95,
            "label": 1,
            "latency_ms": 3.7,
            "threshold": 0.5920564865853702,
            "method": "post",
            "input_mode": "raw",
            "model_sha256": "B" * 64,
        },
        {
            "timestamp": "2026-12-21T09:00:00+00:00",
            "score": 0.5,
            "label": 0,
            "latency_ms": 4.2,
            "threshold": 0.5920564865853702,
            "method": "get<script>",
            "input_mode": "text",
            "model_sha256": "C" * 64,
        },
    ]


def test_build_html_contains_kpis_charts_and_escapes(tmp_path: Path) -> None:
    log = tmp_path / "predictions.jsonl"
    _write_log(log, _sample_records())
    ref = tmp_path / "ref.csv"
    ref.write_text("random_forest_proba\n0.2\n0.4\n0.6\n", encoding="utf-8")

    page = dashboard.build_html(log_path=log, reference_path=ref, reference_column="random_forest_proba")
    assert "Web Attack Detection" in page
    assert "Distribution des scores" in page
    assert "Score dans le temps" in page
    assert "Dernières prédictions" in page
    assert "<svg" in page
    assert "Prédictions" in page
    assert "3" in page
    assert "get&lt;script&gt;" in page
    assert "get<script>" not in page
    assert "Dérive" in page
    assert "PSI" in page and "KS" in page


def test_build_html_empty_log(tmp_path: Path) -> None:
    page = dashboard.build_html(log_path=tmp_path / "absent.jsonl")
    assert "Aucune prédiction enregistrée" in page
    assert "Aucune référence fournie" in page


def test_main_writes_dashboard_with_refresh(tmp_path: Path) -> None:
    log = tmp_path / "predictions.jsonl"
    _write_log(log, _sample_records())
    out = tmp_path / "dashboard.html"
    code = dashboard.main(["--log", str(log), "--out", str(out), "--refresh", "30"])
    assert code == 0
    assert out.is_file()
    content = out.read_text(encoding="utf-8")
    assert 'http-equiv="refresh" content="30"' in content
    assert "<!doctype html>" in content
