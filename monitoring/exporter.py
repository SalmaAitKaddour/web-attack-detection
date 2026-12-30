"""exporter.py - Exportateur Prometheus des métriques de monitoring (dérive, feedback).

Lit les journaux JSONL produits par l'API et expose un endpoint ``/metrics`` au
format texte Prometheus, scrapé par Prometheus puis visualisé dans Grafana.

Métriques exposées :
  - volume, taux d'alertes, taux de scores incertains, quantiles de scores ;
  - latence p95, répartition par empreinte de modèle ;
  - PSI / KS et statut de dérive par rapport au jeu de référence ;
  - precision / recall / F1 issus des labels terrain (``feedback_eval``).

Lancement :

    python -m monitoring.exporter --host 0.0.0.0 --port 9101
    python -m monitoring.exporter --once   # affiche les métriques et quitte
"""
from __future__ import annotations

import argparse
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

try:
    from monitoring import drift_check, feedback_eval
except ImportError:  # exécution directe : python monitoring/exporter.py
    import drift_check  # type: ignore[no-redef]
    import feedback_eval  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = ROOT / "monitoring" / "logs" / "predictions.jsonl"
DEFAULT_FEEDBACK = ROOT / "monitoring" / "logs" / "feedback.jsonl"


def _escape(value: Any) -> str:
    text = str(value)
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _f(value: Any) -> str:
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return "0"


def _sample(name: str, value: Any, labels: dict[str, Any] | None = None) -> str:
    if labels:
        label_text = ",".join(f'{k}="{_escape(v)}"' for k, v in sorted(labels.items()))
        return f"{name}{{{label_text}}} {_f(value)}"
    return f"{name} {_f(value)}"


def build_metrics_text(
    log_path: Path = DEFAULT_LOG,
    reference_path: Path | None = None,
    reference_column: str | None = None,
    feedback_path: Path | None = DEFAULT_FEEDBACK,
    psi_warn: float = drift_check.PSI_WARN,
    psi_alert: float = drift_check.PSI_ALERT,
    ks_warn: float = drift_check.KS_WARN,
    ks_alert: float = drift_check.KS_ALERT,
) -> str:
    """Construit le texte d'exposition Prometheus à partir des journaux."""
    lines: list[str] = []
    scrape_ok = 1
    summary: dict[str, Any] = {}
    drift: dict[str, Any] | None = None

    try:
        report = drift_check.build_report(
            log_path=Path(log_path),
            reference_path=Path(reference_path) if reference_path is not None else None,
            reference_column=reference_column,
            psi_warn=psi_warn,
            psi_alert=psi_alert,
            ks_warn=ks_warn,
            ks_alert=ks_alert,
        )
        summary = report["summary"]
        drift = report.get("drift")
    except Exception:
        scrape_ok = 0
        try:
            records, skipped = drift_check.read_log(Path(log_path))
            summary = drift_check.summarize(records, skipped)
        except Exception:
            summary = {}

    lines += [
        "# HELP web_attack_logged_predictions Nombre de prédictions dans le journal JSONL.",
        "# TYPE web_attack_logged_predictions gauge",
        _sample("web_attack_logged_predictions", summary.get("n", 0)),
        "# HELP web_attack_logged_skipped_lines Lignes illisibles ignorées dans le journal.",
        "# TYPE web_attack_logged_skipped_lines gauge",
        _sample("web_attack_logged_skipped_lines", summary.get("skipped_lines", 0)),
        "# HELP web_attack_logged_alert_rate Proportion de prédictions avec label=1.",
        "# TYPE web_attack_logged_alert_rate gauge",
        _sample("web_attack_logged_alert_rate", summary.get("alert_rate", 0)),
        "# HELP web_attack_logged_uncertain_rate Proportion de scores entre 0.2 et 0.8.",
        "# TYPE web_attack_logged_uncertain_rate gauge",
        _sample("web_attack_logged_uncertain_rate", summary.get("uncertain_rate", 0)),
    ]

    score_q = summary.get("score") or {}
    lines += [
        "# HELP web_attack_logged_score_quantile Quantiles des scores journalisés.",
        "# TYPE web_attack_logged_score_quantile gauge",
    ]
    for quantile in ("p50", "p90", "p95", "p99"):
        if quantile in score_q:
            lines.append(
                _sample(
                    "web_attack_logged_score_quantile",
                    score_q[quantile],
                    {"quantile": f"{int(quantile[1:]) / 100:g}"},
                )
            )

    latency_q = summary.get("latency_ms") or {}
    lines += [
        "# HELP web_attack_logged_latency_p95_ms Latence p95 des prédictions journalisées (ms).",
        "# TYPE web_attack_logged_latency_p95_ms gauge",
        _sample("web_attack_logged_latency_p95_ms", latency_q.get("p95", 0)),
    ]

    lines += [
        "# HELP web_attack_logged_model_predictions Nombre de prédictions par empreinte de modèle.",
        "# TYPE web_attack_logged_model_predictions gauge",
    ]
    for model_sha, count in sorted((summary.get("by_model") or {}).items()):
        lines.append(
            _sample(
                "web_attack_logged_model_predictions",
                count,
                {"model_sha256": model_sha},
            )
        )

    lines += [
        "# HELP web_attack_drift_status Statut de dérive (1 pour le statut courant).",
        "# TYPE web_attack_drift_status gauge",
    ]
    status = (drift or {}).get("status", "unknown") if drift is not None else "unknown"
    for possible in ("ok", "warn", "alert", "unknown"):
        lines.append(
            _sample(
                "web_attack_drift_status",
                1 if status == possible else 0,
                {"status": possible},
            )
        )

    lines += [
        "# HELP web_attack_drift_psi Indice PSI entre les scores courants et la référence.",
        "# TYPE web_attack_drift_psi gauge",
    ]
    if drift and drift.get("psi") is not None:
        lines.append(_sample("web_attack_drift_psi", drift["psi"]))
    lines += [
        "# HELP web_attack_drift_ks Statistique KS entre les scores courants et la référence.",
        "# TYPE web_attack_drift_ks gauge",
    ]
    if drift and drift.get("ks") is not None:
        lines.append(_sample("web_attack_drift_ks", drift["ks"]))
    lines += [
        "# HELP web_attack_drift_reference_scores Nombre de scores de référence.",
        "# TYPE web_attack_drift_reference_scores gauge",
        _sample("web_attack_drift_reference_scores", (drift or {}).get("reference_n", 0)),
        "# HELP web_attack_drift_current_scores Nombre de scores courants analysés.",
        "# TYPE web_attack_drift_current_scores gauge",
        _sample("web_attack_drift_current_scores", (drift or {}).get("current_n", 0)),
    ]

    feedback: dict[str, Any] = {}
    if feedback_path is not None and Path(feedback_path).is_file():
        try:
            feedback = feedback_eval.evaluate(Path(log_path), Path(feedback_path))
        except Exception:
            scrape_ok = 0
            feedback = {}
    else:
        feedback = {
            "n_feedback": 0,
            "n_matched": 0,
            "metrics": {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "accuracy": 0.0,
            },
        }
    fb_metrics = feedback.get("metrics") or {}
    lines += [
        "# HELP web_attack_feedback_labels Nombre de labels terrain enregistrés.",
        "# TYPE web_attack_feedback_labels gauge",
        _sample("web_attack_feedback_labels", feedback.get("n_feedback", 0)),
        "# HELP web_attack_feedback_matched Nombre de prédictions appariées à un label terrain.",
        "# TYPE web_attack_feedback_matched gauge",
        _sample("web_attack_feedback_matched", feedback.get("n_matched", 0)),
        "# HELP web_attack_feedback_precision Precision réelle sur les labels terrain.",
        "# TYPE web_attack_feedback_precision gauge",
        _sample("web_attack_feedback_precision", fb_metrics.get("precision", 0)),
        "# HELP web_attack_feedback_recall Rappel réel sur les labels terrain.",
        "# TYPE web_attack_feedback_recall gauge",
        _sample("web_attack_feedback_recall", fb_metrics.get("recall", 0)),
        "# HELP web_attack_feedback_f1 F1 réel sur les labels terrain.",
        "# TYPE web_attack_feedback_f1 gauge",
        _sample("web_attack_feedback_f1", fb_metrics.get("f1", 0)),
        "# HELP web_attack_feedback_accuracy Accuracy réelle sur les labels terrain.",
        "# TYPE web_attack_feedback_accuracy gauge",
        _sample("web_attack_feedback_accuracy", fb_metrics.get("accuracy", 0)),
        "# HELP web_attack_exporter_last_scrape_success Indique si le dernier calcul a réussi.",
        "# TYPE web_attack_exporter_last_scrape_success gauge",
        _sample("web_attack_exporter_last_scrape_success", scrape_ok),
        "# HELP web_attack_exporter_last_scrape_timestamp_seconds Horodatage Unix du calcul.",
        "# TYPE web_attack_exporter_last_scrape_timestamp_seconds gauge",
        _sample("web_attack_exporter_last_scrape_timestamp_seconds", time.time()),
    ]
    return "\n".join(lines) + "\n"


def make_handler(render: Callable[[], str]) -> type[BaseHTTPRequestHandler]:
    """Crée un handler HTTP minimal exposant ``/metrics``."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in ("/", "/metrics"):
                self.send_response(404)
                self.end_headers()
                return
            try:
                body = render().encode("utf-8")
                self.send_response(200)
                self.send_header(
                    "Content-Type", "text/plain; version=0.0.4; charset=utf-8"
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:  # pragma: no cover
                self.send_response(500)
                self.end_headers()
                self.wfile.write(f"Erreur exportateur : {exc}".encode("utf-8"))

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--feedback", type=Path, default=DEFAULT_FEEDBACK)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--reference-column", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9101)
    parser.add_argument(
        "--once", action="store_true", help="Affiche les métriques puis quitte."
    )
    args = parser.parse_args(argv)

    reference_column = args.reference_column
    if (
        args.reference is not None
        and args.reference.suffix.lower() == ".csv"
        and reference_column is None
    ):
        reference_column = "random_forest_proba"

    def render() -> str:
        return build_metrics_text(
            log_path=args.log,
            reference_path=args.reference,
            reference_column=reference_column,
            feedback_path=args.feedback,
        )

    if args.once:
        print(render(), end="")
        return 0

    server = ThreadingHTTPServer((args.host, args.port), make_handler(render))
    print(
        f"Exportateur Prometheus monitoring : http://{args.host}:{args.port}/metrics "
        "(Ctrl+C pour arrêter)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
