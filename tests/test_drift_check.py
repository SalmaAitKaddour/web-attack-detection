"""Tests de monitoring/drift_check.py (synthèse + PSI/KS + CLI)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from monitoring import drift_check as dc


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def test_psi_identical_is_zero_and_shifted_is_positive() -> None:
    ref = np.linspace(0.0, 1.0, 100)
    assert dc.psi(ref, ref) == 0.0
    shifted = np.linspace(0.5, 1.0, 100)
    assert dc.psi(ref, shifted) > 0.25


def test_ks_statistic_detects_shift() -> None:
    ref = np.linspace(0.0, 1.0, 100)
    assert dc.ks_statistic(ref, ref) == 0.0
    shifted = np.linspace(0.5, 1.0, 100)
    assert dc.ks_statistic(ref, shifted) >= 0.5


def test_summarize_counts_rates_and_skips() -> None:
    records = [
        {"score": 0.1, "label": 0, "latency_ms": 2.0, "timestamp": "2026-12-20T10:00:00+00:00",
         "model_sha256": "A", "input_mode": "raw"},
        {"score": 0.5, "label": 0, "latency_ms": 4.0, "timestamp": "2026-12-20T11:00:00+00:00",
         "model_sha256": "A", "input_mode": "text"},
        {"score": 0.9, "label": 1, "latency_ms": 6.0, "timestamp": "2026-12-21T09:00:00+00:00",
         "model_sha256": "A", "input_mode": "raw"},
    ]
    summary = dc.summarize(records, skipped=2)
    assert summary["n"] == 3
    assert summary["skipped_lines"] == 2
    assert summary["alert_rate"] == pytest.approx(1 / 3)
    assert summary["uncertain_rate"] == pytest.approx(1 / 3)
    assert summary["by_model"] == {"A": 3}
    assert summary["by_input_mode"] == {"raw": 2, "text": 1}
    assert summary["by_day"] == {"2026-12-20": 2, "2026-12-21": 1}
    assert summary["first_timestamp"].startswith("2026-12-20")
    assert summary["last_timestamp"].startswith("2026-12-21")


def test_build_report_with_csv_reference(tmp_path: Path) -> None:
    log = tmp_path / "predictions.jsonl"
    _write_jsonl(log, [{"score": 0.9, "label": 1}, {"score": 0.95, "label": 1}])
    ref = tmp_path / "ref.csv"
    ref.write_text("random_forest_proba\n0.05\n0.10\n0.15\n", encoding="utf-8")

    report = dc.build_report(log, reference_path=ref, reference_column="random_forest_proba")
    assert report["summary"]["n"] == 2
    assert report["drift"]["status"] == "alert"
    assert report["drift"]["psi"] >= 0.25


def test_main_exit_codes(tmp_path: Path) -> None:
    missing = tmp_path / "absent.jsonl"
    assert dc.main(["--log", str(missing)]) == 2

    log = tmp_path / "predictions.jsonl"
    _write_jsonl(log, [{"score": 0.1, "label": 0}])
    out = tmp_path / "report.json"
    assert dc.main(["--log", str(log), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary"]["n"] == 1
    assert report["drift"] is None
