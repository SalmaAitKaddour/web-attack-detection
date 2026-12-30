"""dashboard.py - Dashboard HTML autonome pour le monitoring du modèle gelé.

Lit le journal JSONL des prédictions (``monitoring/logs/predictions.jsonl``,
écrit par l'API) et, en option, une référence pour calculer PSI/KS via
``monitoring.drift_check``. Génère un fichier HTML sans dépendance externe
(CSS + SVG intégrés), ou sert le dashboard en local avec ``--serve``.

Exemples :
    python -m monitoring.dashboard --log monitoring/logs/predictions.jsonl \
        --reference reports/final_eval_test_v1_predictions.csv \
        --reference-column random_forest_proba \
        --out monitoring/dashboard.html

    python -m monitoring.dashboard --serve --port 8501
"""
from __future__ import annotations

import argparse
import html
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

try:
    from monitoring import drift_check
except ImportError:  # exécution directe : python monitoring/dashboard.py
    import drift_check  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = ROOT / "monitoring" / "logs" / "predictions.jsonl"
DEFAULT_OUT = ROOT / "monitoring" / "dashboard.html"

COLORS = {
    "bg": "#f2f6fc",
    "panel": "#ffffff",
    "panel2": "#f9fbff",
    "text": "#0f172a",
    "muted": "#5b6b82",
    "accent": "#2563eb",
    "green": "#0f9f6e",
    "amber": "#c2740a",
    "red": "#dc2626",
    "violet": "#7c3aed",
    "grid": "#e2e8f0",
}

STATUS_LABEL = {
    "ok": ("Stable", "ok"),
    "warn": ("À surveiller", "warn"),
    "alert": ("Dérive détectée", "alert"),
    "unknown": ("Indéterminé", "warn"),
}


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _short_ts(ts: Any) -> str:
    if not ts:
        return "—"
    text = str(ts)
    return text.replace("T", " ")[:19]


def _histogram(values: list[float], lo: float, hi: float, bins: int) -> tuple[list[str], list[int]]:
    if hi <= lo:
        hi = lo + 1.0
    counts = [0] * bins
    width = (hi - lo) / bins
    for value in values:
        idx = int((value - lo) / width)
        if idx < 0:
            idx = 0
        elif idx >= bins:
            idx = bins - 1
        counts[idx] += 1
    labels = [f"{lo + i * width:.1f}–{lo + (i + 1) * width:.1f}" for i in range(bins)]
    return labels, counts


def _svg_bars(
    labels: list[str],
    values: list[int | float],
    color: str = COLORS["accent"],
    width: int = 560,
    height: int = 220,
    y_fmt: Callable[[float], str] | None = None,
) -> str:
    if not values or max(values) <= 0:
        return '<p class="empty">Aucune donnée à afficher.</p>'
    y_fmt = y_fmt or (lambda v: f"{v:.0f}")
    ml, mr, mt, mb = 46, 14, 16, 42
    pw, ph = width - ml - mr, height - mt - mb
    maxv = float(max(values))
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart">']
    for i in range(4):
        frac = i / 3
        y = mt + ph - frac * ph
        parts.append(
            f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" '
            f'stroke="{COLORS["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="axis">'
            f'{_e(y_fmt(maxv * frac))}</text>'
        )
    n = len(values)
    slot = pw / n
    bar_w = max(4.0, min(44.0, slot * 0.72))
    for i, (label, value) in enumerate(zip(labels, values)):
        h = (float(value) / maxv) * ph if maxv else 0.0
        x = ml + i * slot + (slot - bar_w) / 2
        y = mt + ph - h
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(h, 0):.1f}" '
            f'rx="3" fill="{color}"><title>{_e(label)} : {_e(y_fmt(float(value)))}</title></rect>'
        )
        if n <= 14 or i in (0, n // 2, n - 1):
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{height - mb + 16}" text-anchor="middle" '
                f'class="axis">{_e(label)}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def _svg_score_timeline(records: list[dict[str, Any]], threshold: float | None) -> str:
    points = []
    for rec in records[-150:]:
        try:
            score = float(rec["score"])
        except (KeyError, TypeError, ValueError):
            continue
        points.append((rec.get("timestamp"), score, rec.get("label")))
    if not points:
        return '<p class="empty">Aucune prédiction enregistrée.</p>'

    width, height = 560, 220
    ml, mr, mt, mb = 46, 16, 16, 36
    pw, ph = width - ml - mr, height - mt - mb
    y_of = lambda v: mt + ph - max(0.0, min(1.0, float(v))) * ph
    x_of = lambda i: ml + (i / max(1, len(points) - 1)) * pw if len(points) > 1 else ml + pw / 2

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart">']
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = y_of(tick)
        parts.append(
            f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" '
            f'stroke="{COLORS["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="axis">{tick:.2f}</text>'
        )
    if threshold is not None:
        yt = y_of(threshold)
        parts.append(
            f'<line x1="{ml}" y1="{yt:.1f}" x2="{width - mr}" y2="{yt:.1f}" '
            f'stroke="{COLORS["red"]}" stroke-width="1.5" stroke-dasharray="6 4"/>'
        )
        parts.append(
            f'<text x="{width - mr}" y="{yt - 6:.1f}" text-anchor="end" class="axis" '
            f'fill="{COLORS["red"]}">seuil {threshold:.3f}</text>'
        )
    poly = " ".join(f"{x_of(i):.1f},{y_of(s):.1f}" for i, (_, s, _) in enumerate(points))
    parts.append(
        f'<polyline points="{poly}" fill="none" stroke="{COLORS["accent"]}" '
        f'stroke-width="2" stroke-linejoin="round"/>'
    )
    for i, (_, score, label) in enumerate(points):
        color = COLORS["red"] if (threshold is not None and score >= threshold) else COLORS["green"]
        parts.append(
            f'<circle cx="{x_of(i):.1f}" cy="{y_of(score):.1f}" r="2.6" fill="{color}">'
            f'<title>{_e(_short_ts(points[i][0]))} — score {score:.4f} — label {_e(label)}</title>'
            f'</circle>'
        )
    parts.append(
        f'<text x="{ml}" y="{height - 10}" class="axis">{_e(_short_ts(points[0][0]))}</text>'
    )
    parts.append(
        f'<text x="{width - mr}" y="{height - 10}" text-anchor="end" class="axis">'
        f'{_e(_short_ts(points[-1][0]))}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _status_badge(status: str) -> str:
    label, cls = STATUS_LABEL.get(status, (status, "warn"))
    return f'<span class="badge {cls}">{_e(label)}</span>'


def _recent_rows(records: list[dict[str, Any]], limit: int = 15) -> str:
    if not records:
        return '<tr><td colspan="7" class="empty">Aucune prédiction enregistrée.</td></tr>'
    rows = []
    for rec in list(reversed(records))[:limit]:
        label = rec.get("label")
        label_cls = "alert" if label == 1 else "ok"
        label_text = "Injection" if label == 1 else "Normal"
        try:
            score = f"{float(rec.get('score')):.4f}"
        except (TypeError, ValueError):
            score = "—"
        try:
            latency = f"{float(rec.get('latency_ms', 0)):.1f} ms"
        except (TypeError, ValueError):
            latency = "—"
        rows.append(
            "<tr>"
            f"<td>{_e(_short_ts(rec.get('timestamp')))}</td>"
            f"<td><code>{_e(rec.get('method', '—'))}</code></td>"
            f"<td>{_e(rec.get('input_mode', '—'))}</td>"
            f"<td class='num'>{_e(score)}</td>"
            f"<td><span class='badge {label_cls}'>{label_text}</span></td>"
            f"<td class='num'>{_e(latency)}</td>"
            f"<td><code>{_e(str(rec.get('model_sha256', '—'))[:12])}</code></td>"
            "</tr>"
        )
    return "".join(rows)


def build_html(
    log_path: Path = DEFAULT_LOG,
    reference_path: Path | None = None,
    reference_column: str | None = None,
    psi_warn: float = drift_check.PSI_WARN,
    psi_alert: float = drift_check.PSI_ALERT,
    ks_warn: float = drift_check.KS_WARN,
    ks_alert: float = drift_check.KS_ALERT,
    refresh: int = 0,
) -> str:
    """Construit le dashboard HTML complet à partir des logs et de la référence."""
    records, skipped = drift_check.read_log(Path(log_path))
    report = drift_check.build_report(
        log_path=Path(log_path),
        reference_path=reference_path,
        reference_column=reference_column,
        psi_warn=psi_warn,
        psi_alert=psi_alert,
        ks_warn=ks_warn,
        ks_alert=ks_alert,
    )
    summary = report["summary"]
    drift = report.get("drift")

    threshold = None
    for rec in reversed(records):
        if rec.get("threshold") is not None:
            try:
                threshold = float(rec["threshold"])
                break
            except (TypeError, ValueError):
                continue

    scores = []
    latencies = []
    for rec in records:
        try:
            scores.append(float(rec["score"]))
        except (KeyError, TypeError, ValueError):
            pass
        try:
            if rec.get("latency_ms") is not None:
                latencies.append(float(rec["latency_ms"]))
        except (TypeError, ValueError):
            pass

    score_labels, score_counts = _histogram(scores, 0.0, 1.0, 10)
    max_lat = max(latencies) if latencies else 0.0
    lat_labels, lat_counts = _histogram(latencies, 0.0, max_lat if max_lat > 0 else 1.0, 10)
    lat_labels = [f"{label} ms" for label in lat_labels]

    by_day = summary.get("by_day", {})
    day_labels = [d[5:] if len(d) >= 10 else d for d in by_day.keys()]
    day_values = list(by_day.values())

    latency_p95 = summary.get("latency_ms", {}).get("p95")
    last_ts = summary.get("last_timestamp")
    alert_rate = float(summary.get("alert_rate", 0.0)) * 100.0
    uncertain_rate = float(summary.get("uncertain_rate", 0.0)) * 100.0
    models = summary.get("by_model", {})
    model_chips = "".join(
        f"<code title='{_e(sha)}'>{_e(str(sha)[:12])}</code> ×{_e(count)} "
        for sha, count in models.items()
    ) or "—"

    if drift:
        drift_html = f"""
        <div class="drift-head">
          <div>
            <h2>Dérive vs référence</h2>
            <p class="muted">Référence : <code>{_e(drift.get("reference"))}</code>
            {('· colonne ' + _e(drift.get("reference_column"))) if drift.get("reference_column") else ''}
            · {_e(drift.get("reference_n"))} scores de référence</p>
          </div>
          {_status_badge(drift.get("status", "unknown"))}
        </div>
        <div class="kpis drift-kpis">
          <div class="kpi"><span>PSI</span><strong>{_e('—' if drift.get('psi') is None else f"{drift['psi']:.4f}")}</strong>
            <small>seuils {psi_warn:.2f} / {psi_alert:.2f}</small></div>
          <div class="kpi"><span>KS</span><strong>{_e('—' if drift.get('ks') is None else f"{drift['ks']:.4f}")}</strong>
            <small>seuils {ks_warn:.2f} / {ks_alert:.2f}</small></div>
          <div class="kpi"><span>Prédictions analysées</span><strong>{_e(drift.get("current_n"))}</strong>
            <small>journal courant</small></div>
        </div>
        """
    else:
        drift_html = f"""
        <div class="drift-head">
          <div>
            <h2>Dérive vs référence</h2>
            <p class="muted">Aucune référence fournie. Relancer avec
            <code>--reference reports/final_eval_test_v1_predictions.csv --reference-column random_forest_proba</code>
            pour calculer PSI et KS.</p>
          </div>
          {_status_badge("unknown")}
        </div>
        """

    refresh_meta = (
        f'<meta http-equiv="refresh" content="{int(refresh)}">' if refresh and refresh > 0 else ""
    )
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    skipped_note = (
        f" · <span class='warn-text'>{_e(skipped)} lignes illisibles ignorées</span>"
        if skipped
        else ""
    )

    css = f"""
    :root {{
      --bg:{COLORS['bg']}; --panel:{COLORS['panel']}; --panel2:{COLORS['panel2']};
      --text:{COLORS['text']}; --muted:{COLORS['muted']}; --accent:{COLORS['accent']};
      --green:{COLORS['green']}; --amber:{COLORS['amber']}; --red:{COLORS['red']};
      --violet:{COLORS['violet']}; --grid:{COLORS['grid']};
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; background:radial-gradient(1200px 600px at 10% -10%, #e3edff 0%, var(--bg) 55%);
      color:var(--text); font-family:ui-sans-serif,system-ui,-apple-system,'Segoe UI',Roboto,Arial,sans-serif; }}
    .wrap {{ max-width:1280px; margin:0 auto; padding:28px 22px 48px; }}
    header {{ display:flex; flex-wrap:wrap; gap:14px; align-items:flex-end; justify-content:space-between;
      margin-bottom:22px; }}
    h1 {{ margin:0; font-size:1.7rem; letter-spacing:-0.02em; color:#0b1b34; }}
    h1 span {{ color:var(--accent); }}
    h2 {{ margin:0 0 6px; font-size:1.02rem; font-weight:650; color:#12213d; }}
    .subtitle {{ color:var(--muted); margin:6px 0 0; font-size:.9rem; }}
    .pill {{ display:inline-flex; gap:8px; align-items:center; padding:7px 12px; border-radius:999px;
      background:#fff; border:1px solid var(--grid); color:var(--muted); font-size:.8rem;
      box-shadow:0 2px 8px rgba(15,23,42,.04); }}
    .panel {{ background:linear-gradient(180deg, #ffffff 0%, var(--panel2) 100%);
      border:1px solid var(--grid); border-radius:16px; padding:18px 18px 16px;
      box-shadow:0 10px 30px rgba(15,23,42,.06); }}
    .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin:14px 0 18px; }}
    .kpi {{ background:#fff; border:1px solid var(--grid); border-radius:14px; padding:14px 16px;
      box-shadow:0 4px 14px rgba(15,23,42,.04); }}
    .kpi span {{ display:block; color:var(--muted); font-size:.78rem; text-transform:uppercase;
      letter-spacing:.06em; }}
    .kpi strong {{ display:block; font-size:1.55rem; margin-top:6px; font-variant-numeric:tabular-nums; color:#0b1b34; }}
    .kpi small {{ color:var(--muted); font-size:.75rem; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:16px; margin-top:16px; }}
    .card {{ background:#fff; border:1px solid var(--grid); border-radius:14px; padding:14px 16px;
      box-shadow:0 4px 14px rgba(15,23,42,.04); }}
    .card p.note {{ color:var(--muted); font-size:.8rem; margin:2px 0 8px; }}
    .chart {{ width:100%; height:auto; display:block; }}
    .axis {{ fill:var(--muted); font-size:10px; }}
    .empty {{ color:var(--muted); font-size:.88rem; padding:18px 0; text-align:center; }}
    .badge {{ display:inline-block; padding:4px 9px; border-radius:999px; font-size:.75rem; font-weight:700; }}
    .badge.ok {{ background:#e8f8f1; color:#0b7a55; border:1px solid #b7ebd5; }}
    .badge.warn {{ background:#fff6e5; color:#9a5b00; border:1px solid #f6d9a8; }}
    .badge.alert {{ background:#fdecec; color:#b91c1c; border:1px solid #f7baba; }}
    .drift-head {{ display:flex; justify-content:space-between; gap:14px; align-items:flex-start; }}
    .muted {{ color:var(--muted); font-size:.85rem; }}
    .warn-text {{ color:var(--amber); }}
    code {{ background:#eef2f7; color:#1e293b; padding:2px 6px; border-radius:6px; font-size:.82em; }}
    table {{ width:100%; border-collapse:collapse; font-size:.86rem; }}
    th {{ text-align:left; color:var(--muted); font-weight:600; padding:10px 8px; border-bottom:1px solid var(--grid); }}
    td {{ padding:9px 8px; border-bottom:1px solid #edf1f7; }}
    tr:last-child td {{ border-bottom:none; }}
    tbody tr:hover {{ background:#f8fbff; }}
    td.num {{ font-variant-numeric:tabular-nums; }}
    footer {{ color:var(--muted); font-size:.78rem; margin-top:20px; text-align:right; }}
    @media (max-width:700px) {{ .grid {{ grid-template-columns:1fr; }} }}
    """

    body = f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{refresh_meta}
<title>Web Attack Detection — Monitoring</title>
<style>{css}</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Web Attack Detection <span>· Monitoring</span></h1>
      <p class="subtitle">Random Forest gelé <code>v1-freeze</code> · seuil {_e('—' if threshold is None else f'{threshold:.4f}')}
      · modèles : {model_chips}</p>
    </div>
    <div class="pill">Dernière mise à jour : {_e(generated)}</div>
  </header>

  <section class="panel">
    <div class="drift-head">
      <div>
        <h2>Vue d'ensemble</h2>
        <p class="muted">Journal : <code>{_e(log_path)}</code>{skipped_note}</p>
      </div>
    </div>
    <div class="kpis">
      <div class="kpi"><span>Prédictions</span><strong>{_e(summary.get('n', 0))}</strong><small>total journalisé</small></div>
      <div class="kpi"><span>Taux d'alertes</span><strong>{alert_rate:.2f} %</strong><small>label = 1</small></div>
      <div class="kpi"><span>Scores incertains</span><strong>{uncertain_rate:.2f} %</strong><small>score entre 0,2 et 0,8</small></div>
      <div class="kpi"><span>Latence p95</span><strong>{_e('—' if latency_p95 is None else f'{latency_p95:.1f} ms')}</strong><small>traitement /predict</small></div>
      <div class="kpi"><span>Dernière prédiction</span><strong style="font-size:1rem">{_e(_short_ts(last_ts))}</strong><small>{len(records)} enregistrements</small></div>
    </div>
  </section>

  <section class="panel" style="margin-top:16px">
    {drift_html}
  </section>

  <section class="grid">
    <div class="card">
      <h2>Distribution des scores</h2>
      <p class="note">Probabilité d'injection P(classe = 1), 10 classes de 0 à 1.</p>
      {_svg_bars(score_labels, score_counts, COLORS['accent'])}
    </div>
    <div class="card">
      <h2>Score dans le temps</h2>
      <p class="note">150 dernières prédictions · ligne rouge = seuil gelé.</p>
      {_svg_score_timeline(records, threshold)}
    </div>
    <div class="card">
      <h2>Volume par jour</h2>
      <p class="note">Nombre de requêtes analysées par jour (UTC).</p>
      {_svg_bars(day_labels, day_values, COLORS['violet'])}
    </div>
    <div class="card">
      <h2>Distribution des latences</h2>
      <p class="note">Temps de traitement de /predict en millisecondes.</p>
      {_svg_bars(lat_labels, lat_counts, COLORS['green'], y_fmt=lambda v: f"{v:.0f}")}
    </div>
  </section>

  <section class="panel" style="margin-top:16px">
    <h2>Dernières prédictions</h2>
    <p class="muted">Le texte brut n'est pas journalisé (empreinte SHA-256 uniquement).</p>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr><th>Horodatage</th><th>Méthode</th><th>Entrée</th><th>Score</th><th>Label</th><th>Latence</th><th>Modèle</th></tr>
        </thead>
        <tbody>{_recent_rows(records)}</tbody>
      </table>
    </div>
  </section>

  <footer>Généré par <code>monitoring.dashboard</code> · {_e(generated)}</footer>
</div>
</body>
</html>
"""
    return body


def _make_handler(
    render: Callable[[], str],
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path not in ("/", "/index.html"):
                self.send_response(404)
                self.end_headers()
                return
            try:
                content = render().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except Exception as exc:  # pragma: no cover
                self.send_response(500)
                self.end_headers()
                self.wfile.write(f"Erreur génération dashboard : {exc}".encode("utf-8"))

        def log_message(self, fmt: str, *args: Any) -> None:  # silence
            return

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="Journal JSONL des prédictions.")
    parser.add_argument("--reference", type=Path, default=None, help="Scores de référence (.csv ou .jsonl).")
    parser.add_argument("--reference-column", default=None, help="Colonne de score si la référence est un CSV.")
    parser.add_argument("--psi-warn", type=float, default=drift_check.PSI_WARN)
    parser.add_argument("--psi-alert", type=float, default=drift_check.PSI_ALERT)
    parser.add_argument("--ks-warn", type=float, default=drift_check.KS_WARN)
    parser.add_argument("--ks-alert", type=float, default=drift_check.KS_ALERT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Fichier HTML généré.")
    parser.add_argument("--refresh", type=int, default=30, help="Rafraîchissement auto en secondes (0 = désactivé).")
    parser.add_argument("--serve", action="store_true", help="Servir le dashboard en HTTP local.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args(argv)

    ref_column = args.reference_column
    if args.reference is not None and args.reference.suffix.lower() == ".csv" and ref_column is None:
        ref_column = "random_forest_proba"

    def render() -> str:
        return build_html(
            log_path=args.log,
            reference_path=args.reference,
            reference_column=ref_column,
            psi_warn=args.psi_warn,
            psi_alert=args.psi_alert,
            ks_warn=args.ks_warn,
            ks_alert=args.ks_alert,
            refresh=args.refresh,
        )

    if args.serve:
        server = ThreadingHTTPServer((args.host, args.port), _make_handler(render))
        print(f"Dashboard monitoring : http://{args.host}:{args.port}/ (Ctrl+C pour arrêter)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    content = render()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(content, encoding="utf-8")
    print(f"Dashboard écrit : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
