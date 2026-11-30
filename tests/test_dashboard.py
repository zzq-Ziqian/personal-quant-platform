import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from threading import Event
from unittest.mock import MagicMock

import polars as pl
import pytest
import requests
from click.testing import CliRunner

from quant_platform.cli import cli
from quant_platform.config import PlatformConfig
from quant_platform.dashboard.core import DEFAULT_SYMBOLS, Dashboard, Sessions
from quant_platform.dashboard.refresh import RefreshJob
from quant_platform.dashboard.server import dashboard_server
from quant_platform.live.provider import _analyze_estimates_and_valuation
from quant_platform.storage import LakehouseBusy, LakehouseStore


def test_exchange_session_gates_holiday_and_short_close():
    sessions = Sessions()
    assert sessions.latest_closed(datetime(2026, 11, 26, 20, tzinfo=UTC)) == date(2026, 11, 25)
    assert sessions.latest_closed(datetime(2026, 11, 27, 17, 59, tzinfo=UTC)) == date(2026, 11, 25)
    assert sessions.latest_closed(datetime(2026, 11, 27, 18, tzinfo=UTC)) == date(2026, 11, 27)
    assert sessions.next(date(2026, 11, 27)) == date(2026, 11, 30)


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = PlatformConfig()
    store = LakehouseStore(cfg.paths)
    clock = [datetime(2026, 11, 29, 20, tzinfo=UTC)]
    dash = Dashboard(cfg, store, ("MU",), lambda: clock[0])
    expected = date(2026, 11, 27)
    entry = dash.sessions.next(expected)
    sessions = dash.sessions.calendar.sessions_in_range(date(2026, 10, 20), date(2026, 12, 31))
    prices = []
    for session in sessions:
        day = session.date()
        for symbol in ("MU", "SPY", "XLK"):
            amount = 100 + (day - date(2026, 10, 20)).days if symbol == "MU" else 100
            prices.append((symbol, day, float(amount), float(amount), 1000))
    store.write_parquet_atomic(
        pl.DataFrame(prices, schema=["symbol", "date", "close", "adj_close", "volume"], orient="row"),
        store.daily_prices_path,
    )
    filing = date(2026, 10, 30)
    store.write_parquet_atomic(
        pl.DataFrame(
            [
                {
                    "symbol": "MU",
                    "date": expected,
                    "is_eligible": True,
                    "score_rank": 2,
                    "eligible_count": 500,
                    "gics_sector": "Information Technology",
                    "dist_sma_200": 0.03,
                    "sma_200": 110.0,
                    "membership_mode": "current",
                    "filed_date": filing,
                    "quality_composite": 1.0,
                }
            ]
        ),
        store.features_path,
    )
    snapshot = store.create_run_dir("analyze")
    store.write_json({"as_of_utc": "2026-11-29T19:00:00+00:00"}, snapshot / "market_regime.json")
    store.write_parquet_atomic(
        pl.DataFrame(
            [
                {
                    "symbol": "MU",
                    "live_date": expected,
                    "next_earnings_date": date(2026, 12, 17),
                    "eps_rev_net_30d": 2,
                    "filed_date": filing,
                    "quality_composite": 1.0,
                    "verdict": "BUY (QUALITY DIP)",
                }
            ]
        ),
        snapshot / "dossiers.parquet",
    )
    return dash, clock, entry


def test_forward_journal_freezes_decision_and_records_regular_session_fill(app):
    dash, clock, entry = app
    wait = dash.log("MU", "dip", "Issuer confirmation missing")["id"]
    assert dash.log("MU", "dip", "Retry") == {"id": wait, "created": False}
    dash.verify_earnings("MU", date(2026, 12, 16), "https://issuer.example/results")
    conflict = dash.cards()["cards"][0]["playbooks"]["dip"]
    assert conflict["status"] == "WAIT"
    assert "dates conflict" in " ".join(conflict["reasons"])
    dash.verify_earnings("MU", date(2026, 12, 17), "https://issuer.example/results")
    setup = dash.cards()["cards"][0]["playbooks"]["dip"]
    assert setup["status"] == "READY TO PAPER"
    assert any("Verified earnings" in check for check in setup["passed"])
    ready = dash.log("MU", "dip", "Verified")["id"]
    assert ready != wait
    assert dash.journal()[0]["outcomes"][5]["status"] == "Pending"

    with pytest.raises(ValueError, match="planned regular session"):
        dash.fill(ready, 144, 143, 145)
    clock[0] = datetime.combine(entry, datetime.min.time(), tzinfo=UTC).replace(hour=15)
    assert dash.journal()[0]["can_fill"]
    with pytest.raises(ValueError, match="baseline only"):
        dash.fill(wait, 144, 143, 145)
    dash.fill(ready, 144, 143, 145)
    # An intraday re-log of the same completed-session signal now schedules following-day entry.
    following = dash.log("MU", "dip", "Tuesday plan")
    assert following["created"] and following["id"] != ready
    with pytest.raises(ValueError, match="already recorded"):
        dash.fill(ready, 144, 143, 145)

    clock[0] = datetime(2026, 12, 9, 22, tzinfo=UTC)
    entries = {row["id"]: row for row in dash.journal()}
    assert entries[wait]["outcomes"][5]["paper"] is None
    assert entries[wait]["outcomes"][5]["baseline"] is not None
    recorded = entries[ready]
    assert recorded["snapshot"]["card"]["earnings_receipt"]["upcoming"] == "2026-12-17"
    assert recorded["paper_status"] == "Recorded fill"
    outcome = recorded["outcomes"][5]
    assert outcome["status"] == "Observed"
    assert outcome["exit_session"] == date(2026, 12, 7)
    assert outcome["paper"] == pytest.approx(148 / 144 * 0.999**2 - 1)
    assert outcome["excess_spy"] == outcome["paper"]


def test_missing_entry_does_not_skip_to_later_prices(app):
    dash, clock, entry = app
    dash.verify_earnings("MU", date(2026, 12, 17), "https://issuer.example/results")
    dash.log("MU", "dip", "")
    path = dash.store.daily_prices_path
    prices = pl.read_parquet(path).filter(~((pl.col("symbol") == "MU") & (pl.col("date") == entry)))
    dash.store.write_parquet_atomic(prices, path)
    clock[0] = datetime(2026, 12, 9, 22, tzinfo=UTC)
    row = dash.journal()[0]
    assert row["paper_status"] == "Missing entry mark"
    assert row["outcomes"][5]["paper"] is None
    assert row["outcomes"][5]["status"] == "Missing marks"


def test_loopback_html_and_origin_checked_api(app):
    dash, _, _ = app
    with dashboard_server(dash, 0) as server, ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(server.serve_forever)
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            page = requests.get(url, timeout=5)
            assert page.ok and "Decision board" in page.text
            assert requests.get(url + "/dashboard.js", timeout=5).ok
            data = requests.get(url + "/api/dashboard", timeout=5).json()
            assert data["cards"][0]["symbol"] == "MU"
            payload = {"symbol": "MU", "playbook": "dip"}
            assert requests.post(url + "/api/ideas", json=payload, timeout=5).status_code == 403
            local = requests.post(url + "/api/ideas", json=payload, headers={"Origin": url}, timeout=5)
            assert local.ok
            saved = requests.get(url + "/api/dashboard", timeout=5).json()["journal"][0]
            assert saved["id"] == local.json()["id"]
            assert requests.get(url, headers={"Host": "untrusted.example"}, timeout=5).status_code == 403
        finally:
            server.shutdown()


def test_dashboard_ingest_is_origin_checked_and_runs_one_background_job(app, monkeypatch):
    dash, _, _ = app
    entered, finish = Event(), Event()
    starts = []

    def refresh(job):
        starts.append(job)
        entered.set()
        assert finish.wait(timeout=5)
        return "Prices and dossiers refreshed."

    monkeypatch.setattr(RefreshJob, "_refresh", refresh)
    with dashboard_server(dash, 0) as server, ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(server.serve_forever)
        origin = f"http://127.0.0.1:{server.server_port}"
        url = origin + "/api/ingest"
        try:
            assert requests.get(url, timeout=5).json()["status"] == "idle"
            assert requests.post(url, json={}, timeout=5).status_code == 403
            assert requests.post(url, json={}, headers={"Origin": origin}, timeout=5).status_code == 202
            assert entered.wait(timeout=5)
            duplicate = requests.post(url, json={}, headers={"Origin": origin}, timeout=5)
            assert duplicate.status_code == 202 and duplicate.json()["status"] == "running"
            assert len(starts) == 1
            finish.set()
            deadline = time.monotonic() + 5
            while True:
                status = requests.get(url, timeout=5).json()
                if status["status"] != "running" or time.monotonic() >= deadline:
                    break
                time.sleep(0.01)
            assert status["status"] == "complete"
            assert status["message"] == "Prices and dossiers refreshed."
            assert datetime.fromisoformat(status["finished_at"]).tzinfo is not None
        finally:
            finish.set()
            server.shutdown()


def test_lakehouse_writer_lock_can_nest_but_excludes_other_writers(app):
    dash, _, _ = app
    other = LakehouseStore(dash.store.paths)
    with dash.store.update_lock(), dash.store.update_lock():
        with pytest.raises(LakehouseBusy), other.update_lock():
            pytest.fail("Second writer entered the lakehouse")
    with other.update_lock():
        assert other.paths == dash.store.paths


def test_past_earnings_are_not_returned_as_upcoming():
    class PastCalendar:
        calendar = {"Earnings Date": [date(2000, 1, 1)]}

    result = _analyze_estimates_and_valuation(PastCalendar(), 100.0)
    assert result["next_earnings_date"] is None
    assert result["days_to_earnings"] is None


def test_incomplete_dossier_is_wait_after_close_and_newest_capture_wins(app):
    dash, clock, _ = app
    clock[0] = datetime(2026, 11, 27, 19, tzinfo=UTC)
    dash.verify_earnings("MU", date(2026, 12, 17), " https://issuer.example/results ")
    latest = next(dash.store.paths.runs_dir.glob("analyze_*"))
    dash.store.write_json({"as_of_utc": "2026-11-27T17:00:00+00:00"}, latest / "market_regime.json")
    setup = dash.cards()["cards"][0]
    assert setup["earnings_receipt"]["source"] == "https://issuer.example/results"
    assert "after the latest session closes" in " ".join(setup["playbooks"]["dip"]["reasons"])
    early_name = dash.store.paths.runs_dir / "watchlist_2000"
    early_name.mkdir()
    dash.store.write_json({"as_of_utc": "2026-11-27T18:10:00+00:00"}, early_name / "market_regime.json")
    dash.store.write_parquet_atomic(
        pl.read_parquet(latest / "dossiers.parquet"), early_name / "watchlist_dossiers.parquet"
    )
    assert dash.cards()["cards"][0]["playbooks"]["dip"]["status"] == "READY TO PAPER"
    with pytest.raises(ValueError, match="decision changed"):
        dash.log("MU", "dip", "", shown={"status": "WAIT"})


def test_dashboard_cli_uses_configured_watchlist_and_accepts_overrides(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server = MagicMock()
    monkeypatch.setattr("quant_platform.dashboard.server.dashboard_server", server)
    config = tmp_path / "dashboard.yaml"
    watchlist = ["NIO", "SPY", *[f"TEST{i}" for i in range(38)], "BRK.B", "BRK-B"]
    config.write_text("universe:\n  watchlist: [" + ", ".join(watchlist) + "]\n")
    command = ["--config", str(config), "dashboard"]

    runner = CliRunner()
    assert runner.invoke(cli, command).exit_code == 0
    assert server.call_args.args[0].symbols == (*watchlist[:-2], "BRK-B")
    assert runner.invoke(cli, [*command, "nvda", "SPY"]).exit_code == 0
    assert server.call_args.args[0].symbols == ("NVDA", "SPY")
    config.write_text("universe:\n  watchlist: []\n")
    assert runner.invoke(cli, command).exit_code == 0
    assert server.call_args.args[0].symbols == DEFAULT_SYMBOLS


def test_cards_handle_etfs_missing_prices_and_positions_outside_board(app):
    original, clock, _ = app
    cfg = original.cfg
    cfg.universe.positions = ["MU", "brk.b"]
    cfg.universe.cash_etf = "SPY"
    dash = Dashboard(cfg, original.store, ("SPY", "UNKNOWN"), lambda: clock[0])

    data = dash.cards()
    etf, missing = data["cards"]
    assert etf["instrument"] == "etf"
    assert etf["close"] == 100
    assert etf["playbooks"]["observe"]["status"] == "WAIT"
    assert "earnings" not in " ".join(etf["playbooks"]["observe"]["reasons"])
    assert missing["close"] is None and missing["history"] == []
    assert "Missing tradable" in missing["playbooks"]["observe"]["reasons"][0]
    assert missing["instrument"] == "unknown"
    assert [holding["symbol"] for holding in data["holdings"]] == ["MU", "BRK-B"]
    with pytest.raises(ValueError, match="unavailable for this instrument"):
        dash.log("SPY", "trend", "")
    with pytest.raises(ValueError, match="individual stocks"):
        dash.verify_earnings("SPY", date(2026, 12, 17), "https://issuer.example/results")
    assert dash.log("SPY", "observe", "")["created"]
    assert dash.journal()[0]["paper_status"] == "Observed only"


def test_expired_earnings_receipt_requests_a_new_date(app):
    dash, clock, _ = app
    dash.verify_earnings("MU", date(2026, 12, 17), "https://issuer.example/results")
    clock[0] = datetime(2026, 12, 18, 20, tzinfo=UTC)
    card = dash.cards()["cards"][0]
    assert card["earnings_receipt_expired"]
    assert card["earnings_action"] == "verify"
    assert card["playbooks"]["dip"]["status"] == "WAIT"


def test_upgrade_preserves_legacy_journal(app):
    dash, _, _ = app
    with sqlite3.connect(dash.db_path) as con:
        con.execute(
            "CREATE TABLE paper_ideas AS SELECT "
            "'old' id, 'MU' symbol, 'dip' playbook, '2026-11-27' decision_session, "
            "'2026-11-29T19:00:00+00:00' created_at, '2026-11-30' entry_session, "
            "'{}' snapshot, 'WAIT' status, 'preserve this note' thesis, NULL fill"
        )
        con.execute("PRAGMA user_version = 1")
    with dash.connect() as con:
        old = con.execute("SELECT thesis FROM journal_entries WHERE id='old'").fetchone()
        assert old[0] == "preserve this note"
        assert con.execute("PRAGMA user_version").fetchone()[0] == 2
