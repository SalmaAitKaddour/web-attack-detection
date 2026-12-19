"""
tail_and_score.py - Test live : lit le log nginx du lab Juice Shop, score chaque requête,
puis résume (détection, fausses alertes, délai).

Chaque ligne du log est un JSON (voir lab/juice_shop/nginx.conf) :
    {"time", "method", "uri", "body", "status", "label", "scenario", "run"}
`label` vient de l'en-tête X-Label envoyé par les générateurs : "0" (normal), "1" (injection)
ou "" (trafic non étiqueté, par ex. les fichiers .js du navigateur). Seules les requêtes
étiquetées entrent dans les métriques ; les autres sont comptées à part.

Le texte envoyé au modèle est construit comme pour le jeu de test (build_test_text.py) :
    text = normalize_request(method, uri, body)

Deux façons de scorer :
  --api URL          POST {"text": ...} -> {"label": 0/1, "score": float}   
  --local-model F    charge F (.joblib) directement, sans API

Exemples (depuis la racine du dépôt) :
    # rejouer un log existant avec le modèle local
    python lab/live_test/tail_and_score.py --log lab/juice_shop/logs/lab.log --local-model models/logreg_baseline.joblib

    # suivre le log en direct et interroger l'API
    python lab/live_test/tail_and_score.py --follow --api http://localhost:8000/predict --out reports/live_test.csv

Arrêt du suivi : Ctrl+C (le résumé est affiché).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocessing.normalize import normalize_request  # noqa: E402

DEFAULT_LOG = ROOT / "lab" / "juice_shop" / "logs" / "lab.log"
DEFAULT_API = "http://localhost:8000/predict"


# --------------------------------------------------------------------------
# Lecture du log
# --------------------------------------------------------------------------
def read_lines(path: Path, follow: bool, from_start: bool, poll: float, idle_timeout: float):
    """Génère les lignes complètes du log. En mode suivi, attend les nouvelles lignes."""
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        if follow and not from_start:
            f.seek(0, 2)  # on ne regarde que le trafic qui arrive après le lancement
        buf = ""
        idle_since = time.monotonic()
        while True:
            chunk = f.readline()
            if chunk:
                buf += chunk
                if buf.endswith("\n"):
                    yield buf
                    buf = ""
                    idle_since = time.monotonic()
                continue
            if not follow:
                if buf:
                    yield buf
                return
            try:  # log vidé ou tourné : on repart du début
                if path.stat().st_size < f.tell():
                    f.seek(0)
                    buf = ""
            except OSError:
                pass
            if idle_timeout and time.monotonic() - idle_since > idle_timeout:
                return
            time.sleep(poll)


def parse_line(line: str):
    line = line.strip()
    if not line:
        return None
    try:
        rec = json.loads(line)
    except ValueError:
        return None
    if not isinstance(rec, dict) or "method" not in rec or "uri" not in rec:
        return None
    return rec


def true_label(rec) -> int | None:
    v = str(rec.get("label", "")).strip()
    return int(v) if v in ("0", "1") else None


def log_age_s(rec) -> float | None:
    """Secondes entre l'horodatage nginx (précision 1 s) et maintenant."""
    try:
        t = datetime.fromisoformat(rec["time"])
        return max(0.0, (datetime.now(timezone.utc) - t).total_seconds())
    except (KeyError, ValueError, TypeError):
        return None


# --------------------------------------------------------------------------
# Scoreurs
# --------------------------------------------------------------------------
class ApiScorer:
    def __init__(self, url: str, timeout: float = 5.0):
        self.url, self.timeout = url, timeout

    def score(self, text: str):
        data = json.dumps({"text": text}).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        return int(out["label"]), float(out["score"])


class LocalScorer:
    def __init__(self, path: str):
        import joblib
        import __main__

        from src.models.baseline_logreg import LogRegDetector

        # Le .joblib gelé a été sauvegardé sous le nom __main__.LogRegDetector : on dit à
        # Python où trouver la classe, sans toucher au fichier.
        __main__.LogRegDetector = LogRegDetector
        obj = joblib.load(path)
        self.model, self.threshold = obj["model"], float(obj["threshold"])

    def score(self, text: str):
        p = float(self.model.predict_proba([text])[0])
        return int(p >= self.threshold), p


# --------------------------------------------------------------------------
# Résumé
# --------------------------------------------------------------------------
class Stats:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0
        self.unlabeled = self.unlabeled_alerts = self.errors = 0
        self.lat_ms: list[float] = []
        self.lag_s: list[float] = []

    def add(self, y, pred, lat_ms, lag):
        self.lat_ms.append(lat_ms)
        if lag is not None:
            self.lag_s.append(lag)
        if y is None:
            self.unlabeled += 1
            self.unlabeled_alerts += pred
        elif y == 1:
            self.tp += pred
            self.fn += 1 - pred
        else:
            self.fp += pred
            self.tn += 1 - pred

    @staticmethod
    def _p95(xs):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(0.95 * len(xs)))]

    def report(self) -> str:
        n = self.tp + self.fp + self.fn + self.tn
        div = lambda a, b: a / b if b else float("nan")  # noqa: E731
        prec, rec = div(self.tp, self.tp + self.fp), div(self.tp, self.tp + self.fn)
        f1 = div(2 * prec * rec, prec + rec) if n else float("nan")
        lines = [
            "=" * 56,
            f"Requêtes étiquetées : {n}   (non étiquetées : {self.unlabeled}, dont {self.unlabeled_alerts} alertes)",
            f"TP={self.tp}  FP={self.fp}  FN={self.fn}  TN={self.tn}",
            f"Recall (détection) : {rec:.4f}   Precision : {prec:.4f}   F1 : {f1:.4f}",
            f"Fausses alertes (FPR) : {div(self.fp, self.fp + self.tn):.4f}",
        ]
        if self.lat_ms:
            lines.append(f"Latence scoring : moyenne {sum(self.lat_ms) / len(self.lat_ms):.1f} ms, p95 {self._p95(self.lat_ms):.1f} ms")
        if self.lag_s:
            lines.append(f"Délai log -> alerte : moyenne {sum(self.lag_s) / len(self.lag_s):.1f} s, max {max(self.lag_s):.1f} s (précision 1 s)")
        if self.errors:
            lines.append(f"Erreurs de scoring ignorées : {self.errors}")
        lines.append("=" * 56)
        return "\n".join(lines)


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG, help="log nginx du lab (JSON, une ligne par requête)")
    ap.add_argument("--api", default=None, help=f"URL de l'API (défaut {DEFAULT_API})")
    ap.add_argument("--local-model", default=None, help="fichier .joblib à charger sans passer par l'API")
    ap.add_argument("--follow", action="store_true", help="suivre le log en direct (sinon : lire le fichier une fois)")
    ap.add_argument("--from-start", action="store_true", help="avec --follow : commencer au début du fichier")
    ap.add_argument("--labeled-only", action="store_true", help="ne scorer que les requêtes avec X-Label")
    ap.add_argument("--max-lines", type=int, default=0, help="s'arrêter après N requêtes scorées")
    ap.add_argument("--idle-timeout", type=float, default=0, help="avec --follow : s'arrêter après N s sans nouvelle ligne")
    ap.add_argument("--poll", type=float, default=0.5, help="pause entre deux lectures (s)")
    ap.add_argument("--out", type=Path, default=None, help="CSV détaillé (une ligne par requête scorée)")
    args = ap.parse_args()

    if args.api and args.local_model:
        ap.error("choisir --api OU --local-model, pas les deux")
    if not args.log.exists():
        print(f"Log introuvable : {args.log}", file=sys.stderr)
        return 2
    scorer = LocalScorer(args.local_model) if args.local_model else ApiScorer(args.api or DEFAULT_API)

    stats = Stats()
    writer = fh = None
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fh = open(args.out, "w", newline="", encoding="utf-8")
        writer = csv.writer(fh)
        writer.writerow(["time", "method", "uri", "label", "scenario", "pred", "score", "latency_ms", "lag_s", "text"])

    scored = 0
    try:
        for line in read_lines(args.log, args.follow, args.from_start, args.poll, args.idle_timeout):
            rec = parse_line(line)
            if rec is None:
                continue
            y = true_label(rec)
            if args.labeled_only and y is None:
                continue
            text = normalize_request(rec.get("method"), rec.get("uri"), rec.get("body"))
            lag = log_age_s(rec) if args.follow else None
            t0 = time.perf_counter()
            try:
                pred, score = scorer.score(text)
            except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
                stats.errors += 1
                if scored == 0 and stats.errors >= 3:
                    print(f"Scoring impossible ({e}). L'API est-elle lancée ?", file=sys.stderr)
                    return 3
                continue
            lat_ms = (time.perf_counter() - t0) * 1000
            lag_total = None if lag is None else lag + lat_ms / 1000
            stats.add(y, pred, lat_ms, lag_total)
            scored += 1
            if pred:
                print(f"ALERTE score={score:.3f} label={rec.get('label', '')!s:>1} {text[:110]}")
            if writer:
                writer.writerow([rec.get("time"), rec.get("method"), rec.get("uri"), rec.get("label", ""),
                                 rec.get("scenario", ""), pred, f"{score:.6f}", f"{lat_ms:.2f}",
                                 "" if lag_total is None else f"{lag_total:.2f}", text])
            if args.max_lines and scored >= args.max_lines:
                break
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
    finally:
        if fh:
            fh.close()
    print(stats.report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
