"""On-demand, incremental lakehouse refresh for the local dashboard."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from threading import Lock, Thread

import polars as pl

from quant_platform.dashboard.core import Dashboard
from quant_platform.features.momentum import build_features
from quant_platform.ingest.prices import PartialRefreshError, ingest_prices
from quant_platform.ingest.universe import normalize_yahoo_symbol
from quant_platform.live.scanner import analyze_tickers
from quant_platform.report.live_render import save_ticker_analysis_artifacts
from quant_platform.storage import LakehouseBusy

LOGGER = logging.getLogger(__name__)


class RefreshJob:
    def __init__(self, dashboard: Dashboard) -> None:
        self.dashboard = dashboard
        self.lock = Lock()
        self._state = {"status": "idle", "message": ""}

    def status(self) -> dict[str, str]:
        with self.lock:
            return self._state.copy()

    def start(self) -> dict[str, str]:
        with self.lock:
            if self._state["status"] != "running":
                self._state = {"status": "running", "message": "Starting data ingest…"}
                Thread(target=self._run, daemon=True, name="dashboard-ingest").start()
            return self._state.copy()

    def _set(self, status: str, message: str) -> None:
        with self.lock:
            self._state = {"status": status, "message": message}
            if status in {"complete", "failed"}:
                self._state["finished_at"] = datetime.now(UTC).isoformat()

    def _run(self) -> None:
        dash = self.dashboard
        try:
            with dash.store.update_lock():
                message = self._refresh()
        except (LakehouseBusy, PartialRefreshError) as exc:
            self._set("failed", str(exc))
        except Exception:
            LOGGER.exception("Dashboard ingest failed")
            step = self.status()["message"].rstrip("…")
            self._set("failed", f"Data ingest stopped during: {step}. See the dashboard terminal for details.")
        else:
            self._set("complete", message)

    def _refresh(self) -> str:
        dash = self.dashboard
        cfg, store = dash.cfg, dash.store
        session = dash.sessions.latest_closed(dash.clock())
        if not store.universe_path.exists():
            raise PartialRefreshError("Run pq ingest once to initialize the local universe.")
        universe = pl.read_parquet(store.universe_path)
        active = set(universe.filter(pl.col("is_sp500_current") | (pl.col("asset_class") != "equity"))["symbol"])
        benchmarks = {"SPY", normalize_yahoo_symbol(cfg.universe.cash_etf)}
        tracked = sorted(set(dash.symbols) | set(dash.positions))
        symbols = active | dash.etfs | benchmarks | set(tracked)
        self._set("running", f"Downloading recent daily prices through {session}…")

        def progress(done: int, total: int) -> None:
            self._set("running", f"Downloading recent daily prices ({done}/{total} symbols checked)…")

        def recheck(count: int) -> None:
            self._set("running", f"Reconciling historical price adjustments for {count} tickers…")

        prices, _ = ingest_prices(
            sorted(symbols), cfg.ingest, store,
            through_session=session, progress_cb=progress, recheck_cb=recheck,
            required_symbols=sorted(active or benchmarks), benchmark_symbols=sorted(benchmarks),
            sec_id_map=dict(universe.select("symbol", "security_id").iter_rows()),
        )
        priced = set(
            prices.filter(
                (pl.col("date") == session) & (pl.col("volume") > 0) & pl.col("symbol").is_in(tracked)
            )["symbol"]
        )

        self._set("running", "Rebuilding features and stock ranks…")
        features = build_features(cfg.features, store)
        self._set("running", "Refreshing tactical dossiers…")
        result = analyze_tickers(tracked, cfg, features=features, universe=universe)
        save_ticker_analysis_artifacts(result, cfg, store)
        dossiers = set(result.dossiers["symbol"])
        gaps = []
        if len(priced) < len(tracked):
            gaps.append(f"Missing {session} close: {', '.join(sorted(set(tracked) - priced))}.")
        if len(dossiers) < len(tracked):
            gaps.append(f"No tactical dossier: {', '.join(sorted(set(tracked) - dossiers))}.")
        coverage = f"{session} close for {len(priced)}/{len(tracked)} tickers. {len(dossiers)} dossiers refreshed."
        return " ".join([coverage, *gaps])
