"""Tests des garde-fous gel v1-freeze pour le Random Forest."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.models import random_forest as rf
from src.preprocessing import build_csic


TEXTS = [
    "get /a?id=1' or 1=1--",
    "get /index.jsp",
    "post /login email=admin'--&password=x",
    "get /rest/products/search?q=orange",
    "get /a?q=<script>alert(1)</script>",
    "get /b?x=1",
]
LABELS = [1, 0, 1, 0, 1, 0]


def test_save_refuses_frozen_artifact_without_flag(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(rf, "is_frozen_artifact", lambda path: True)
    model = rf.RandomForestDetector(n_estimators=5, n_jobs=1).fit(TEXTS, LABELS)
    target = tmp_path / "frozen.joblib"
    with pytest.raises(RuntimeError, match="gelé"):
        model.save(target)
    assert not target.exists()
    model.save(target, allow_frozen_overwrite=True)
    assert target.is_file()


def test_is_frozen_artifact_false_for_missing(tmp_path: Path) -> None:
    assert rf.is_frozen_artifact(tmp_path / "absent.joblib") is False


def test_main_skips_test_set_by_default_and_supports_opt_in(tmp_path: Path, monkeypatch) -> None:
    train = pd.DataFrame({"text": TEXTS, "label": LABELS})
    val = pd.DataFrame({"text": TEXTS, "label": LABELS})
    monkeypatch.setattr(
        rf.pd,
        "read_csv",
        lambda path: train.copy() if "train" in str(path) else val.copy(),
    )
    monkeypatch.setattr(rf, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(rf, "save_feature_importances", lambda model, path=None: None)
    monkeypatch.setattr(rf, "plot_confusion_matrix", lambda *args, **kwargs: None)
    calls = {"eval": 0}

    def fake_eval(model, threshold, test_csv=rf.TEST_CSV, **kwargs):
        calls["eval"] += 1
        return {"evaluated": True}

    monkeypatch.setattr(rf, "evaluate_juiceshop", fake_eval)

    res_default = rf.main(output_path=tmp_path / "model_default.joblib")
    assert "juiceshop_test_v1" not in res_default
    assert calls["eval"] == 0
    assert (tmp_path / "model_default.joblib").is_file()

    res_opt_in = rf.main(
        output_path=tmp_path / "model_optin.joblib", evaluate_test=True
    )
    assert res_opt_in["juiceshop_test_v1"] == {"evaluated": True}
    assert calls["eval"] == 1


def test_build_csic_refuses_frozen_data_overwrite(tmp_path: Path, monkeypatch) -> None:
    out_dir = tmp_path / "processed"
    out_dir.mkdir()
    (out_dir / "train.csv").write_text("text,label\nx,0\n", encoding="utf-8")
    expected = build_csic.FROZEN_SHA256["train.csv"]
    monkeypatch.setattr(build_csic, "sha256_file", lambda path: expected)
    with pytest.raises(RuntimeError, match="gelé"):
        build_csic.build(
            raw_csv=tmp_path / "absent.csv",
            out_dir=out_dir,
            report_dir=tmp_path / "reports",
        )
