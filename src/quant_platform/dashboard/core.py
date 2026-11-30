"""Decision rules, local data snapshots, and a durable forward paper journal."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from urllib.parse import urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd
import polars as pl

from quant_platform.config import PlatformConfig
from quant_platform.ingest.universe import normalize_yahoo_symbol
from quant_platform.live.provider import SECTOR_TO_ETF
from quant_platform.storage import LakehouseStore

NY = ZoneInfo("America/New_York")
PLAYBOOKS = {"dip": 5, "trend": 20, "observe": 20}
OUTCOME_HORIZONS = (1, 5, 20)
DEFAULT_SYMBOLS = ("NVDA", "NIO", "MU")
MAX_SYMBOLS = 250
SYMBOL_RE = re.compile(r"[A-Z0-9][A-Z0-9.-]{0,14}")
ETF_CLASSES = {"index_etf", "sector_etf", "cash_etf", "etf"}


def number(value: object) -> float | None:
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def price(value: object) -> float | None:
    val = number(value)
    return val if val is not None and val > 0 else None


def iso_day(value: object) -> date | None:
    if type(value) is date:
        return value
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


class Sessions:
    def __init__(self) -> None:
        self.calendar = xcals.get_calendar("XNYS")

    def latest_closed(self, now: datetime) -> date:
        day = now.astimezone(NY).date()
        session = self.calendar.date_to_session(day, direction="previous")
        if self.calendar.session_close(session) > pd.Timestamp(now):
            session = self.calendar.previous_session(session)
        return session.date()

    def next(self, day: date) -> date:
        return self.calendar.date_to_session(day + timedelta(days=1), direction="next").date()

    def offset(self, day: date, count: int) -> date:
        return self.calendar.session_offset(day, count).date()

    def during(self, day: date, now: datetime) -> bool:
        current = pd.Timestamp(now)
        return self.calendar.session_open(day) <= current < self.calendar.session_close(day)


class Dashboard:
    def __init__(
        self,
        cfg: PlatformConfig,
        store: LakehouseStore,
        symbols: tuple[str, ...],
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.symbols = symbols
        self.positions = tuple(dict.fromkeys(normalize_yahoo_symbol(symbol) for symbol in cfg.universe.positions))
        self.etfs = {
            normalize_yahoo_symbol(etf.symbol)
            for etf in (*cfg.universe.index_etfs, *cfg.universe.sector_etfs)
        } | {normalize_yahoo_symbol(cfg.universe.cash_etf)}
        self.clock = clock or (lambda: datetime.now(UTC))
        self.sessions = Sessions()
        self.db_path = store.paths.runs_dir / "paper_journal.sqlite3"
        store.ensure_dirs()

    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        con.executescript("""
            CREATE TABLE IF NOT EXISTS journal_entries (
                id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                playbook TEXT NOT NULL,
                decision_session TEXT NOT NULL,
                created_at TEXT NOT NULL,
                entry_session TEXT NOT NULL,
                snapshot TEXT NOT NULL,
                status TEXT NOT NULL,
                thesis TEXT NOT NULL,
                fill TEXT,
                UNIQUE (symbol, playbook, decision_session, entry_session, status)
            );
            CREATE TABLE IF NOT EXISTS earnings (
                symbol TEXT PRIMARY KEY,
                upcoming TEXT NOT NULL,
                source TEXT NOT NULL,
                verified_at TEXT NOT NULL
            );
        """)
        if con.execute("PRAGMA user_version").fetchone()[0] < 2:
            with con:
                con.execute("BEGIN IMMEDIATE")
                old = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='paper_ideas'").fetchone()
                if old:
                    con.execute("INSERT OR IGNORE INTO journal_entries SELECT * FROM paper_ideas")
                con.execute("PRAGMA user_version = 2")
        return con

    def _dossiers(self, now: datetime) -> dict:
        found: dict = {}
        captures = []
        for prefix, artifact in (("analyze", "dossiers.parquet"), ("watchlist", "watchlist_dossiers.parquet")):
            for folder in self.store.paths.runs_dir.glob(f"{prefix}_*"):
                try:
                    captured_at = datetime.fromisoformat(
                        json.loads((folder / "market_regime.json").read_text())["as_of_utc"]
                    )
                    if captured_at.tzinfo is not None and captured_at <= now:
                        captures.append((captured_at, folder / artifact))
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        for captured_at, artifact_path in sorted(captures, reverse=True):
            try:
                rows = pl.read_parquet(artifact_path).filter(pl.col("symbol").is_in(self.symbols))
            except (OSError, pl.exceptions.PolarsError):
                continue
            for row in rows.iter_rows(named=True):
                found.setdefault(row["symbol"], (row, captured_at))
            if len(found) == len(self.symbols):
                break
        return found

    def _bars(self, symbols: set[str], start: date, end: date) -> dict[tuple[str, date], tuple[float, float]]:
        if not self.store.daily_prices_path.exists() or start > end:
            return {}
        rows = (
            pl.scan_parquet(self.store.daily_prices_path)
            .filter(pl.col("symbol").is_in(symbols) & pl.col("date").is_between(start, end) & (pl.col("volume") > 0))
            .select("symbol", "date", "close", "adj_close")
            .collect()
        )
        return {
            (symbol, day): (close, adjusted)
            for symbol, day, close, adjusted in rows.iter_rows()
            if price(close) is not None and price(adjusted) is not None
        }

    def _feature_rows(self, expected: date) -> dict:
        if not self.store.features_path.exists():
            return {}
        frame = (
            pl.scan_parquet(self.store.features_path)
            .filter(pl.col("symbol").is_in(self.symbols) & (pl.col("date") <= expected))
            .sort("date")
            .group_by("symbol")
            .last()
            .collect()
        )
        return {row["symbol"]: row for row in frame.iter_rows(named=True)}

    def _universe_rows(self) -> dict:
        if not self.store.universe_path.exists():
            return {}
        frame = (
            pl.scan_parquet(self.store.universe_path)
            .filter(pl.col("symbol").is_in(set(self.symbols) | set(self.positions)))
            .select("symbol", "security_name", "gics_sector", "asset_class")
            .collect()
        )
        return {row["symbol"]: row for row in frame.iter_rows(named=True)}

    def cards(self, now: datetime | None = None, *, include_history: bool = True) -> dict:
        now = now or self.clock()
        today = now.astimezone(NY).date()
        expected = self.sessions.latest_closed(now)
        entry = self.sessions.next(today if today > expected and self.sessions.calendar.is_session(today) else expected)
        features_path = self.store.features_path
        feature_timestamp = features_path.stat().st_mtime_ns if features_path.exists() else None
        features = self._feature_rows(expected)
        dossiers = self._dossiers(now)
        universe = self._universe_rows()
        with closing(self.connect()) as con:
            verified = {row["symbol"]: dict(row) for row in con.execute("SELECT * FROM earnings")}
        cards = []
        symbols = set(self.symbols) | {"SPY"}
        for symbol in self.symbols:
            feature = features.get(symbol, {})
            dossier, captured_at = dossiers.get(symbol, ({}, None))
            metadata = universe.get(symbol, {})
            name = metadata.get("security_name") or feature.get("security_name") or dossier.get("security_name")
            sector = metadata.get("gics_sector") or feature.get("gics_sector") or dossier.get("gics_sector")
            classification = metadata.get("asset_class") or feature.get("asset_class") or dossier.get("asset_class")
            if symbol in self.etfs or classification in ETF_CLASSES:
                instrument = "etf"
            elif (classification == "equity" and name and name != symbol) or (
                feature and classification in {"equity", None}
            ):
                instrument = "equity"
            else:
                instrument = "unknown"
            benchmark = SECTOR_TO_ETF.get(sector) if instrument == "equity" else None
            symbols.update([benchmark] if benchmark else [])
            card = {
                "symbol": symbol,
                "name": name or symbol,
                "sector": sector,
                "instrument": instrument,
                "benchmark": benchmark,
                "held_in_config": symbol in self.positions,
                "data_session": feature.get("date"),
                "tactical_session": dossier.get("live_date"),
                "tactical_capture": captured_at,
                "fundamentals_date": iso_day(feature.get("filed_date")),
                "tactical_fundamentals_date": iso_day(dossier.get("filed_date")),
                "quality_composite": number(feature.get("quality_composite")),
                "tactical_quality": number(dossier.get("quality_composite")),
                "verdict": dossier.get("verdict"),
                "dip_score": number(dossier.get("dip_buy_score")),
                "rank": feature.get("score_rank"),
                "rank_count": feature.get("eligible_count"),
                "eligible": bool(feature.get("is_eligible")),
                "return_1m": number(feature.get("ret_1m")),
                "above_sma": number(feature.get("dist_sma_200")),
                "sma200": price(feature.get("sma_200")),
                "eps_revisions": number(dossier.get("eps_rev_net_30d")),
                "earnings_receipt": verified.get(symbol) if instrument == "equity" else None,
            }
            reasons = []
            passed = []
            vendor = iso_day(dossier.get("next_earnings_date")) if instrument == "equity" else None
            official = iso_day(verified.get(symbol, {}).get("upcoming"))
            card["vendor_earnings"] = vendor if vendor and vendor >= today else None
            card["earnings_receipt_expired"] = bool(official and official < today)
            card["earnings_action"] = None
            if instrument == "equity":
                if official is None or official < today:
                    reasons.append("Upcoming earnings date needs issuer verification.")
                    card["earnings_action"] = "verify"
                else:
                    if vendor is not None and vendor >= today and vendor != official:
                        reasons.append("Vendor and verified earnings dates conflict.")
                        card["earnings_action"] = "review"
                    if official <= self.sessions.next(entry):
                        reasons.append("Earnings are due by the session after planned entry.")
                    elif card["earnings_action"] is None:
                        passed.append("Verified earnings date is beyond the entry buffer.")
                if feature.get("date") != expected:
                    reasons.append(f"Structural features need the {expected.isoformat()} close.")
                else:
                    passed.append("Structural features cover the latest session.")
                if feature and feature.get("membership_mode") != self.cfg.features.membership_mode:
                    reasons.append("Cached feature membership mode differs from the active configuration.")
                elif feature:
                    passed.append("Feature membership matches the active configuration.")
            card["_reasons"] = reasons
            card["_passed"] = passed
            cards.append(card)

        bars = self._bars(symbols, expected - timedelta(days=100 if include_history else 45), expected)
        inputs = (
            self.store.daily_prices_path, self.store.universe_path,
            self.store.pit_fundamentals_path, self.store.pit_membership_path,
        )
        features_outdated = feature_timestamp is not None and any(
            path.exists() and path.stat().st_mtime_ns > feature_timestamp for path in inputs
        )
        histories: dict[str, list[tuple[date, float]]] = {}
        for (symbol, day), (_, adjusted) in bars.items():
            histories.setdefault(symbol, []).append((day, adjusted))
        session_close = self.sessions.calendar.session_close(expected)
        last_five = self.sessions.offset(expected, -5)
        for card in cards:
            symbol = card["symbol"]
            history = sorted(histories.get(symbol, ()))
            current = bars.get((symbol, expected))
            reasons = card.pop("_reasons")
            passed = card.pop("_passed")
            if current is None:
                reasons.insert(0, f"Missing tradable {expected.isoformat()} close in the local price history.")
            else:
                passed.append(f"Local closing price is available for {expected.isoformat()}.")
            card["close"] = (
                current[0] if current is not None else (bars[(symbol, history[-1][0])][0] if history else None)
            )
            card["close_session"] = history[-1][0] if history else None
            card["recent_low"] = min((adjusted for _, adjusted in history[-20:]), default=None)
            if include_history:
                card["history"] = [{"date": day, "value": val} for day, val in history[-60:]]
            if card["instrument"] != "equity":
                reasons.append(
                    "Paper entry rules are available for individual stocks only."
                    if card["instrument"] == "etf"
                    else "Instrument identity is unconfirmed in the local data."
                )
                card["sector_relative_5d"] = None
                card["playbooks"] = {
                    "observe": {
                        "status": "WAIT",
                        "reasons": reasons,
                        "passed": passed,
                        "horizon": PLAYBOOKS["observe"],
                        "entry_rule": "Log an observation to follow future closing prices.",
                        "invalidation": None,
                    },
                }
                continue
            if features_outdated:
                reasons.append("Rebuild structural features after the local data update.")
            dip_reasons = list(reasons)
            dip_passed = list(passed)
            capture = card["tactical_capture"]
            if capture is None:
                dip_reasons.append("No tactical dossier found. Refresh the watchlist scan.")
            elif card["tactical_session"] != expected or pd.Timestamp(capture) < session_close:
                dip_reasons.append("Refresh the tactical dossier after the latest session closes.")
            else:
                dip_passed.append("Tactical dossier was captured after the latest close.")
            filing = card["fundamentals_date"]
            current_quality = (
                filing is not None and 0 <= (expected - filing).days <= 135 and card["quality_composite"] is not None
            )
            if filing is None:
                dip_reasons.append("No SEC filing-backed quality snapshot is available.")
            elif card["quality_composite"] is None:
                dip_reasons.append(
                    "Filing available. The model could not compute a comparable trailing-year quality score."
                )
            elif not current_quality:
                dip_reasons.append("Filing-backed quality must be present and no more than 135 days old.")
            else:
                dip_passed.append("A current filing-backed quality score is available.")
            if card["eps_revisions"] is None:
                dip_reasons.append("Analyst revisions are unavailable.")
            else:
                dip_passed.append("Analyst revisions are available.")
            if capture is not None and current_quality:
                if card["tactical_quality"] is None or card["tactical_fundamentals_date"] != filing:
                    dip_reasons.append("Refresh the tactical dossier after the structural fundamentals update.")
                else:
                    dip_passed.append("The dossier uses the current filing-backed snapshot.")
            if capture is not None and card["verdict"] != "BUY (QUALITY DIP)":
                dip_reasons.append("Scanner has not identified a quality-dip setup.")
            elif capture is not None:
                dip_passed.append("Tactical scanner flagged a quality-dip setup.")
            if card["recent_low"] is None or len(history) < 20:
                dip_reasons.append("Twenty closing marks are needed to set the dip invalidation level.")
            else:
                dip_passed.append("Twenty closing marks are available for the invalidation level.")
            benchmark = card["benchmark"]
            prior = bars.get((symbol, last_five))
            bench_now = bars.get((benchmark, expected))
            bench_prior = bars.get((benchmark, last_five))
            if current and prior and bench_now and bench_prior:
                card["sector_relative_5d"] = current[1] / prior[1] - bench_now[1] / bench_prior[1]
                if card["sector_relative_5d"] <= 0:
                    dip_reasons.append("Five-session return has not beaten the sector ETF.")
                else:
                    excess = card["sector_relative_5d"] * 100
                    dip_passed.append(f"Beat {benchmark} by {excess:.1f} percentage points over five sessions.")
            else:
                card["sector_relative_5d"] = None
                dip_reasons.append("Five-session sector-relative return is unavailable.")

            trend_reasons = list(reasons)
            trend_passed = list(passed)
            if not card["eligible"]:
                trend_reasons.append("Outside the eligible stock-ranking universe.")
            elif card["rank"] is None or card["rank"] > self.cfg.signals.stock_buy_top_n:
                trend_reasons.append(f"Rank needs to be in the top {self.cfg.signals.stock_buy_top_n}.")
            else:
                trend_passed.append(f"Stock ranks #{card['rank']} in the eligible universe.")
            if self.cfg.features.composite_weights.uses_fundamentals():
                if not current_quality:
                    trend_reasons.append("The active rank requires a current filing-backed quality score.")
                else:
                    trend_passed.append("A current filing-backed quality score supports the active rank.")
            if card["above_sma"] is None:
                trend_reasons.append("The 200-session average is unavailable. It requires 200 closing prices.")
            elif card["above_sma"] <= 0:
                trend_reasons.append("Close has not reclaimed the 200-session average.")
            else:
                trend_passed.append("Close is above the 200-session average.")
            card["playbooks"] = {
                "dip": {
                    "status": "WAIT" if dip_reasons else "READY TO PAPER",
                    "reasons": dip_reasons,
                    "passed": dip_passed,
                    "horizon": 5,
                    "entry_rule": "Quality-dip verdict and positive five-session sector-relative return.",
                    "invalidation": "Adjusted close below the trailing 20-session closing low at decision time.",
                },
                "trend": {
                    "status": "WAIT" if trend_reasons else "READY TO PAPER",
                    "reasons": trend_reasons,
                    "passed": trend_passed,
                    "horizon": 20,
                    "entry_rule": (
                        f"Eligible stock, top-{self.cfg.signals.stock_buy_top_n} rank and close above SMA 200."
                    ),
                    "invalidation": "Adjusted close below the 200-session average recorded at decision time.",
                },
            }
        by_symbol = {card["symbol"]: card for card in cards}
        holdings = []
        for symbol in self.positions:
            metadata = universe.get(symbol, {})
            card = by_symbol.get(symbol, {})
            sector = card.get("sector") or metadata.get("gics_sector")
            etf = symbol in self.etfs or metadata.get("asset_class") in ETF_CLASSES
            benchmark = card.get("benchmark") if card else (None if etf else SECTOR_TO_ETF.get(sector))
            holdings.append({"symbol": symbol, "sector": sector, "benchmark": benchmark})
        return {
            "expected_session": expected,
            "entry_session": entry,
            "cards": cards,
            "holdings": holdings,
            "updated_at": now,
        }

    def verify_earnings(self, symbol: str, upcoming: date, source: str) -> None:
        now = self.clock()
        if not isinstance(source, str):
            raise ValueError("Provide an HTTPS issuer source.")
        today = now.astimezone(NY).date()
        source = source.strip()
        url = urlsplit(source)
        if (
            symbol not in self.symbols
            or not today <= upcoming <= today + timedelta(days=180)
            or url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or len(source) > 400
        ):
            raise ValueError("Provide a future earnings date within 180 days and an HTTPS issuer source.")
        card = next(card for card in self.cards(now, include_history=False)["cards"] if card["symbol"] == symbol)
        if card["instrument"] != "equity":
            raise ValueError("Earnings verification is available for individual stocks only.")
        with closing(self.connect()) as con, con:
            con.execute(
                "INSERT OR REPLACE INTO earnings VALUES (?, ?, ?, ?)",
                (symbol, upcoming.isoformat(), source, now.isoformat()),
            )

    def log(self, symbol: str, playbook: str, thesis: str, shown: dict | None = None) -> dict:
        if symbol not in self.symbols or playbook not in PLAYBOOKS or not isinstance(thesis, str) or len(thesis) > 1000:
            raise ValueError("Select a valid ticker and playbook, with a thesis of up to 1,000 characters.")
        now = self.clock()
        data = self.cards(now, include_history=False)
        card = next(card for card in data["cards"] if card["symbol"] == symbol)
        if playbook not in card["playbooks"]:
            raise ValueError("The selected playbook is unavailable for this instrument.")
        snapshot = {
            "card": card,
            "setup": card["playbooks"][playbook],
            "cost_bps_per_side": self.cfg.backtest.cost_bps_per_side,
        }
        decision = data["expected_session"].isoformat()
        entry = data["entry_session"].isoformat()
        status = snapshot["setup"]["status"]
        if shown is not None and shown != {"decision": decision, "entry": entry, "status": status}:
            raise ValueError("The decision changed. Reload the dashboard and review the entry before logging it.")
        with closing(self.connect()) as con, con:
            created = (
                con.execute(
                    "INSERT INTO journal_entries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL) "
                    "ON CONFLICT(symbol, playbook, decision_session, entry_session, status) DO NOTHING",
                    (
                        uuid4().hex,
                        symbol,
                        playbook,
                        decision,
                        now.isoformat(),
                        entry,
                        json.dumps(snapshot, default=str, allow_nan=False),
                        status,
                        thesis,
                    ),
                ).rowcount
                == 1
            )
            idea_id = con.execute(
                "SELECT id FROM journal_entries "
                "WHERE symbol=? AND playbook=? AND decision_session=? AND entry_session=? AND status=?",
                (symbol, playbook, decision, entry, status),
            ).fetchone()[0]
            return {"id": idea_id, "created": created}

    def fill(self, idea_id: str, amount: float, bid: float | None, ask: float | None) -> None:
        now = self.clock()
        if not isinstance(idea_id, str):
            raise ValueError("Provide a valid journal entry ID.")
        if (
            price(amount) is None
            or (bid is None) != (ask is None)
            or (bid is not None and (price(bid) is None or price(ask) is None or not bid <= amount <= ask))
        ):
            raise ValueError("Provide a positive fill and, optionally, valid bid and ask enclosing it.")
        with closing(self.connect()) as con, con:
            row = con.execute("SELECT * FROM journal_entries WHERE id=?", (idea_id,)).fetchone()
            if row is None or row["fill"] is not None:
                raise ValueError("This paper entry is unavailable or was already recorded.")
            if not self.sessions.during(date.fromisoformat(row["entry_session"]), now):
                raise ValueError("Paper fills can be recorded only during the planned regular session.")
            if json.loads(row["snapshot"])["setup"]["status"] != "READY TO PAPER":
                raise ValueError("A WAIT observation is tracked as a baseline only.")
            fill = {"amount": amount, "bid": bid, "ask": ask, "recorded_at": now.isoformat()}
            updated = con.execute(
                "UPDATE journal_entries SET fill=? WHERE id=? AND fill IS NULL", (json.dumps(fill), idea_id)
            )
            if updated.rowcount != 1:
                raise ValueError("This paper entry was already recorded.")

    def journal(self, now: datetime | None = None) -> list[dict]:
        now = now or self.clock()
        latest = self.sessions.latest_closed(now)
        with closing(self.connect()) as con:
            rows = [
                dict(row) for row in con.execute("SELECT * FROM journal_entries ORDER BY created_at DESC, rowid DESC")
            ]
        if not rows:
            return []
        symbols = {row["symbol"] for row in rows} | {"SPY"}
        for row in rows:
            row["snapshot"] = json.loads(row["snapshot"])
            row["fill"] = json.loads(row["fill"]) if row["fill"] else None
            bench = row["snapshot"]["card"]["benchmark"]
            if bench:
                symbols.add(bench)
        bars = self._bars(symbols, date.fromisoformat(min(row["entry_session"] for row in rows)), latest)
        for row in rows:
            entry = date.fromisoformat(row["entry_session"])
            symbol = row["symbol"]
            bench = row["snapshot"]["card"]["benchmark"]
            start = bars.get((symbol, entry))
            is_ready = row["snapshot"]["setup"]["status"] == "READY TO PAPER"
            fill = row["fill"]
            row["paper_status"] = (
                "Observed only"
                if not is_ready
                else "Recorded fill"
                if fill
                else "Awaiting session"
                if entry > latest
                else "Simulated next close"
                if start
                else "Missing entry mark"
            )
            row["can_fill"] = bool(is_ready and not fill and self.sessions.during(entry, now))
            fee = (1 - row["snapshot"]["cost_bps_per_side"] / 10_000) ** 2
            row["outcomes"] = {}
            for days in OUTCOME_HORIZONS:
                end = self.sessions.offset(entry, days)
                ending = bars.get((symbol, end))
                baseline = ending[1] / start[1] * fee - 1 if start and ending else None
                paper = baseline if is_ready else None
                if is_ready and fill and start and ending:
                    paper = ending[1] / (fill["amount"] * start[1] / start[0]) * fee - 1
                metrics = {"exit_session": end, "baseline": baseline, "paper": paper}
                for label, ticker in (("spy", "SPY"), ("sector", bench)):
                    before = bars.get((ticker, entry))
                    after = bars.get((ticker, end))
                    metrics[label] = after[1] / before[1] - 1 if before and after else None
                    metrics[f"excess_{label}"] = (
                        paper - metrics[label] if paper is not None and metrics[label] is not None else None
                    )
                metrics["status"] = (
                    "Pending" if end > latest else "Observed" if baseline is not None else "Missing marks"
                )
                row["outcomes"][days] = metrics
        return rows
