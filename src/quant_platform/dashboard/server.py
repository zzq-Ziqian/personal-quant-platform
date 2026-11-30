"""Loopback HTTP interface for the dashboard and its SQLite journal."""

from __future__ import annotations

import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files

from quant_platform.dashboard.core import Dashboard, iso_day
from quant_platform.dashboard.refresh import RefreshJob

LOGGER = logging.getLogger(__name__)
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
}


def dashboard_server(dashboard: Dashboard, port: int) -> ThreadingHTTPServer:
    refresh = RefreshJob(dashboard)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code: int, payload: bytes, mime: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, code: int, data: dict) -> None:
            self.respond(code, json.dumps(data, default=str, allow_nan=False).encode(), "application/json")

        def allowed_host(self) -> bool:
            port = self.server.server_address[1]
            host = self.headers.get("Host")
            return host in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self) -> None:
            if not self.allowed_host():
                self.send_json(403, {"error": "Open the dashboard through its loopback address."})
                return
            if self.path in ASSETS:
                asset, mime = ASSETS[self.path]
                data = files("quant_platform.dashboard").joinpath(asset).read_bytes()
                self.respond(200, data, mime)
            elif self.path == "/api/dashboard":
                try:
                    now = dashboard.clock()
                    self.send_json(200, dashboard.cards(now) | {"journal": dashboard.journal(now)})
                except Exception:
                    LOGGER.exception("Could not load dashboard data")
                    self.send_json(500, {"error": "Could not load local dashboard data. Check the terminal output."})
            elif self.path == "/api/ingest":
                self.send_json(200, refresh.status())
            else:
                self.send_json(404, {"error": "Page not found."})

        def do_POST(self) -> None:
            if not self.allowed_host() or self.headers.get("Origin") != f"http://{self.headers.get('Host')}":
                self.send_json(403, {"error": "Open the dashboard through its loopback address."})
                return
            if self.headers.get_content_type() != "application/json":
                self.send_json(415, {"error": "JSON input required."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    raise ValueError("Invalid request length.")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object.")
                if self.path == "/api/ingest":
                    if data:
                        raise ValueError("Data ingest uses the dashboard's configured data sources.")
                    self.send_json(202, refresh.start())
                elif self.path == "/api/ideas":
                    result = dashboard.log(data["symbol"], data["playbook"], data.get("thesis", ""), data.get("shown"))
                    self.send_json(201 if result["created"] else 200, result)
                elif self.path == "/api/fills":
                    dashboard.fill(data["id"], data["amount"], data.get("bid"), data.get("ask"))
                    self.send_json(200, {"ok": True})
                elif self.path == "/api/earnings":
                    upcoming = iso_day(data["date"])
                    if upcoming is None:
                        raise ValueError("Provide an earnings date.")
                    dashboard.verify_earnings(data["symbol"], upcoming, data["source"])
                    self.send_json(200, {"ok": True})
                else:
                    self.send_json(404, {"error": "Page not found."})
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json(400, {"error": str(exc)})
            except Exception:
                LOGGER.exception("Could not save dashboard data")
                self.send_json(500, {"error": "Could not save the journal. Check the terminal output."})

        def log_message(self, fmt: str, *args) -> None:
            LOGGER.debug(fmt, *args)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
