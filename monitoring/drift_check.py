"""drift_check.py - Synthèse et détection de dérive à partir du journal de prédictions.

Lit le journal JSONL écrit par l'API (voir ``serving/app/main.py``), calcule
des statistiques simples (taux d'alertes, distribution des scores, latence)
et compare éventuellement la distribution des scores à une référence :

    python -m monitoring.drift_check \
        --log monitoring/logs/predictions.jsonl \
        --reference reports/final_eval_test_v1_predictions.csv \
        --reference-column random_forest_proba

Sortie : rapport JSON sur stdout (et éventuellement dans ``--out``).
Code retour : 0 = OK/attention, 1 = alerte dérive, 2 = aucune donnée exploitable.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = ROOT / "monitoring" / "logs" / "predictions.jsonl"

# Seuils usuels du PSI : < 0,10 stable ; 0,10–0,25 à surveiller ; >= 0,25 dérive.
PSI_WARN = 0.10
PSI_ALERT = 0.25
KS_WARN = 0.10
KS_ALERT = 0.20
UNCERTAIN_LOW = 0.2
UNCERTAIN_HIGH = 0.8


def read_log(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Lit un JSONL de prédictions ; retourne (enregistrements valides, ignorés)."""
    records: list[dict[str, Any]] = []
    skipped = 0
    if not path.is_file():
        return records, skipped
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(rec, dict) or "score" not in rec:
                skipped += 1
                continue
            records.append(rec)
    return records, skipped


def _scores(records: Iterable[dict[str, Any]]) -> np.ndarray:
    values = []
    for rec in records:
        try:
            values.append(float(rec["score"]))
        except (KeyError, TypeError, ValueError):
            continue
    return np.asarray(values, dtype=float)


def _quantiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {}
    qs = np.quantile(values, [0.5, 0.9, 0.95, 0.99])
    return {
        "mean": round(float(values.mean()), 6),
        "std": round(float(values.std()), 6),
        "min": round(float(values.min()), 6),
        "p50": round(float(qs[0]), 6),
        "p90": round(float(qs[1]), 6),
        "p95": round(float(qs[2]), 6),
        "p99": round(float(qs[3]), 6),
        "max": round(float(values.max()), 6),
    }


def summarize(records: list[dict[str, Any]], skipped: int = 0) -> dict[str, Any]:
    """Statistiques de production à partir des enregistrements du journal."""
    scores = _scores(records)
    labels = [int(r["label"]) for r in records if r.get("label") in (0, 1)]
    latencies = np.asarray(
        [float(r["latency_ms"]) for r in records if r.get("latency_ms") is not None],
        dtype=float,
    )
    timestamps = sorted(str(r["timestamp"]) for r in records if r.get("timestamp"))
    days = Counter(ts[:10] for ts in timestamps)
    n = len(records)
    return {
        "n": n,
        "skipped_lines": skipped,
        "alert_rate": round(sum(labels) / len(labels), 6) if labels else 0.0,
        "uncertain_rate": (
            round(float(np.mean((scores >= UNCERTAIN_LOW) & (scores <= UNCERTAIN_HIGH))), 6)
            if scores.size
            else 0.0
        ),
        "score": _quantiles(scores),
        "latency_ms": _quantiles(latencies),
        "by_model": dict(Counter(str(r.get("model_sha256", "unknown")) for r in records)),
        "by_input_mode": dict(Counter(str(r.get("input_mode", "unknown")) for r in records)),
        "first_timestamp": timestamps[0] if timestamps else None,
        "last_timestamp": timestamps[-1] if timestamps else None,
        "by_day": dict(sorted(days.items())),
    }


def read_reference(path: Path, column: str | None = None) -> np.ndarray:
    """Lit des scores de référence depuis un CSV (colonne ``column``) ou un JSONL."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records, _ = read_log(path)
        return _scores(records)
    if suffix == ".csv":
        values: list[float] = []
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                return np.asarray([], dtype=float)
            col = column or ("score" if "score" in reader.fieldnames else reader.fieldnames[-1])
            if col not in reader.fieldnames:
                raise ValueError(
                    f"Colonne '{col}' absente de {path} "
                    f"(colonnes disponibles : {', '.join(reader.fieldnames)})"
                )
            for row in reader:
                try:
                    values.append(float(row[col]))
                except (TypeError, ValueError):
                    continue
        return np.asarray(values, dtype=float)
    raise ValueError(f"Format de référence non géré : {path} (attendu .csv ou .jsonl)")


def _bins_from_reference(reference: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Bornes internes de bins par quantiles de la référence (fallback fixe)."""
    if reference.size == 0:
        return np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)[1:-1]))
    if edges.size == 0:
        edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return edges


def psi(
    reference: np.ndarray,
    current: np.ndarray,
    edges: np.ndarray | None = None,
    eps: float = 1e-6,
) -> float:
    """Population Stability Index entre deux distributions de scores."""
    if reference.size == 0 or current.size == 0:
        return 0.0
    if edges is None:
        edges = _bins_from_reference(reference)
    ref_counts, _ = np.histogram(reference, bins=np.concatenate(([-np.inf], edges, [np.inf])))
    cur_counts, _ = np.histogram(current, bins=np.concatenate(([-np.inf], edges, [np.inf])))
    ref_pct = ref_counts / reference.size
    cur_pct = cur_counts / current.size
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    """Statistique KS (distance max entre les CDF empiriques)."""
    if reference.size == 0 or current.size == 0:
        return 0.0
    ref = np.sort(reference)
    cur = np.sort(current)
    grid = np.concatenate((ref, cur))
    cdf_ref = np.searchsorted(ref, grid, side="right") / ref.size
    cdf_cur = np.searchsorted(cur, grid, side="right") / cur.size
    return float(np.max(np.abs(cdf_ref - cdf_cur)))


def assess_drift(
    reference: np.ndarray,
    current: np.ndarray,
    psi_warn: float = PSI_WARN,
    psi_alert: float = PSI_ALERT,
    ks_warn: float = KS_WARN,
    ks_alert: float = KS_ALERT,
) -> dict[str, Any]:
    """Calcule PSI + KS et un statut global (ok / warn / alert)."""
    if reference.size == 0 or current.size == 0:
        return {"status": "unknown", "psi": None, "ks": None}
    psi_value = psi(reference, current)
    ks_value = ks_statistic(reference, current)
    status = "ok"
    if psi_value >= psi_alert or ks_value >= ks_alert:
        status = "alert"
    elif psi_value >= psi_warn or ks_value >= ks_warn:
        status = "warn"
    return {
        "status": status,
        "psi": round(psi_value, 6),
        "ks": round(ks_value, 6),
        "psi_thresholds": {"warn": psi_warn, "alert": psi_alert},
        "ks_thresholds": {"warn": ks_warn, "alert": ks_alert},
        "reference_n": int(reference.size),
        "current_n": int(current.size),
    }


def build_report(
    log_path: Path = DEFAULT_LOG,
    reference_path: Path | None = None,
    reference_column: str | None = None,
    psi_warn: float = PSI_WARN,
    psi_alert: float = PSI_ALERT,
    ks_warn: float = KS_WARN,
    ks_alert: float = KS_ALERT,
) -> dict[str, Any]:
    records, skipped = read_log(log_path)
    summary = summarize(records, skipped)
    report: dict[str, Any] = {"log": str(log_path), "summary": summary, "drift": None}
    if reference_path is not None:
        reference_scores = read_reference(reference_path, reference_column)
        current_scores = _scores(records)
        drift = assess_drift(
            reference_scores,
            current_scores,
            psi_warn=psi_warn,
            psi_alert=psi_alert,
            ks_warn=ks_warn,
            ks_alert=ks_alert,
        )
        drift["reference"] = str(reference_path)
        drift["reference_column"] = reference_column
        report["drift"] = drift
    return report


def send_webhook(url: str, report: dict[str, Any], timeout: float = 5.0) -> bool:
    """POST le rapport JSON vers un webhook (alerte) ; n'interrompt jamais le script."""
    payload = json.dumps(report, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            return 200 <= int(status) < 300
    except Exception as exc:  # réseau/webhook indisponible -> avertissement seulement
        print(f"Avertissement : webhook non envoyé ({exc})", file=sys.stderr)
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="Journal JSONL des prédictions.")
    parser.add_argument("--reference", type=Path, default=None, help="Scores de référence (.csv ou .jsonl).")
    parser.add_argument(
        "--reference-column",
        default=None,
        help="Colonne de probabilité si la référence est un CSV (défaut : random_forest_proba).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Écrire le rapport JSON dans ce fichier.")
    parser.add_argument("--webhook-url", default=None, help="URL appelée en POST JSON si dérive (alert).")
    parser.add_argument("--psi-warn", type=float, default=PSI_WARN)
    parser.add_argument("--psi-alert", type=float, default=PSI_ALERT)
    parser.add_argument("--ks-warn", type=float, default=KS_WARN)
    parser.add_argument("--ks-alert", type=float, default=KS_ALERT)
    args = parser.parse_args(argv)

    ref_column = args.reference_column
    if args.reference is not None and args.reference.suffix.lower() == ".csv" and ref_column is None:
        ref_column = "random_forest_proba"

    report = build_report(
        log_path=args.log,
        reference_path=args.reference,
        reference_column=ref_column,
        psi_warn=args.psi_warn,
        psi_alert=args.psi_alert,
        ks_warn=args.ks_warn,
        ks_alert=args.ks_alert,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")

    if report["summary"]["n"] == 0:
        return 2
    drift = report.get("drift")
    if drift and drift.get("status") == "alert":
        if args.webhook_url:
            send_webhook(args.webhook_url, report)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
