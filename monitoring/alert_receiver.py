"""alert_receiver.py - Récepteur webhook local pour Alertmanager.

Reçoit les notifications POST d'Alertmanager (``/webhook``) et les ajoute au
journal JSONL ``monitoring/logs/alerts.jsonl`` afin de pouvoir démontrer la
chaîne d'alerte complète sans service externe. Pour envoyer les alertes vers
Slack/Discord/n8n, remplacer l'URL du receiver dans
``monitoring/alertmanager/alertmanager.yml``.

    python -m monitoring.alert_receiver --host 0.0.0.0 --port 5005
"""
from __future__ import annotations

import argparse
import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "monitoring" / "logs" / "alerts.jsonl"
_WRITE_LOCK = threading.Lock()


def _summarize_alertmanager_payload(payload: Any) -> dict[str, Any]:
    """Extrait un résumé compact du payload Alertmanager v4."""
    if not isinstance(payload, dict):
        return {"raw": payload}
    alerts = []
    for alert in payload.get("alerts", []) or []:
        if not isinstance(alert, dict):
            continue
        alerts.append(
            {
                "status": alert.get("status"),
                "alertname": (alert.get("labels") or {}).get("alertname"),
                "severity": (alert.get("labels") or {}).get("severity"),
                "summary": (alert.get("annotations") or {}).get("summary"),
                "description": (alert.get("annotations") or {}).get("description"),
                "startsAt": alert.get("startsAt"),
                "endsAt": alert.get("endsAt"),
            }
        )
    return {
        "receiver": payload.get("receiver"),
        "status": payload.get("status"),
        "groupKey": payload.get("groupKey"),
        "commonLabels": payload.get("commonLabels"),
        "commonAnnotations": payload.get("commonAnnotations"),
        "externalURL": payload.get("externalURL"),
        "alerts": alerts,
    }


def append_alert_record(payload: Any, path: Path = DEFAULT_OUT) -> dict[str, Any]:
    """Journalise une notification d'alerte (fail-safe : retourne le résumé)."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": "alertmanager",
        "notification": _summarize_alertmanager_payload(payload),
    }
    try:
        line = json.dumps(record, ensure_ascii=False)
        with _WRITE_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except OSError:
        pass
    return record


def make_handler(out_path: Path):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] in ("/", "/health"):
                self._json(200, {"status": "ok", "out": str(out_path)})
                return
            self._json(404, {"detail": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] != "/webhook":
                self._json(404, {"detail": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._json(400, {"detail": "invalid JSON"})
                return
            append_alert_record(payload, out_path)
            self._json(200, {"status": "recorded"})

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.out))
    print(f"Récepteur d'alertes : http://{args.host}:{args.port}/webhook -> {args.out}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
