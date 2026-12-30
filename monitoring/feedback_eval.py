"""feedback_eval.py - Évalue le Random Forest avec les labels terrain.

Joint le journal des prédictions (``predictions.jsonl``, champ ``request_id``)
et le journal des labels terrain (``feedback.jsonl``, écrit par ``POST
/feedback``) puis calcule la matrice de confusion et precision/recall/F1.

    python -m monitoring.feedback_eval \
        --predictions monitoring/logs/predictions.jsonl \
        --feedback monitoring/logs/feedback.jsonl

Code retour : 0 si au moins une prédiction est appariée, 2 sinon.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    from monitoring import drift_check
except ImportError:  # exécution directe : python monitoring/feedback_eval.py
    import drift_check  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = ROOT / "monitoring" / "logs" / "predictions.jsonl"
DEFAULT_FEEDBACK = ROOT / "monitoring" / "logs" / "feedback.jsonl"


def read_feedback(path: Path) -> tuple[dict[str, int], int]:
    """Lit le JSONL de labels terrain ; garde le dernier label par request_id."""
    latest: dict[str, int] = {}
    skipped = 0
    if not path.is_file():
        return latest, skipped
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                request_id = str(rec["request_id"])
                label = int(rec["true_label"])
                if label not in (0, 1) or not request_id:
                    raise ValueError("label ou request_id invalide")
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                skipped += 1
                continue
            latest[request_id] = label
    return latest, skipped


def evaluate(predictions_path: Path, feedback_path: Path) -> dict[str, Any]:
    """Calcule les métriques sur les prédictions ayant un label terrain."""
    records, skipped_predictions = drift_check.read_log(Path(predictions_path))
    feedback, skipped_feedback = read_feedback(Path(feedback_path))
    by_id: dict[str, dict[str, Any]] = {}
    for rec in records:
        request_id = rec.get("request_id")
        if request_id:
            by_id[str(request_id)] = rec

    matched: list[tuple[int, int]] = []
    for request_id, true_label in feedback.items():
        rec = by_id.get(request_id)
        if rec is None:
            continue
        try:
            predicted = int(rec["label"])
        except (KeyError, TypeError, ValueError):
            continue
        if predicted not in (0, 1):
            continue
        matched.append((true_label, predicted))

    tp = sum(1 for true, pred in matched if true == 1 and pred == 1)
    tn = sum(1 for true, pred in matched if true == 0 and pred == 0)
    fp = sum(1 for true, pred in matched if true == 0 and pred == 1)
    fn = sum(1 for true, pred in matched if true == 1 and pred == 0)
    n = len(matched)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    accuracy = (tp + tn) / n if n else 0.0
    return {
        "n_predictions": len(records),
        "n_feedback": len(feedback),
        "n_matched": n,
        "skipped_predictions": skipped_predictions,
        "skipped_feedback": skipped_feedback,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "metrics": {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "accuracy": round(accuracy, 6),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--feedback", type=Path, default=DEFAULT_FEEDBACK)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = evaluate(args.predictions, args.feedback)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["n_matched"] > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
