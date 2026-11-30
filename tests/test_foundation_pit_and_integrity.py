"""Focused regression tests for PIT membership, safe refresh, ML candidate separation, and exits."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from quant_platform.backtest.engine import (
    _lock_untradeable_weights,
    _monthly_execution_schedule,
    _simulate_holding_period,
    run_backtest,
)
from quant_platform.config import IngestConfig, PathsConfig, PlatformConfig
from quant_platform.features.momentum import compute_features
from quant_platform.health import generate_data_health_report
from quant_platform.ingest.membership import (
    active_sp500_members_on_date,
    build_ticker_aliases_table,
    make_security_id,
    parse_fja_sp500_csv,
)
from quant_platform.ingest.prices import (
    PRICE_SCHEMA,
    PartialRefreshError,
    _reconstruct_as_traded_close,
    ingest_prices,
)
from quant_platform.models.ranker import (
    _apply_ml_scores_to_features,
    build_monthly_ml_samples,
)
from quant_platform.report.render import save_backtest_artifacts
from quant_platform.storage import LakehouseStore


def test_pit_membership_intervals_aliases_and_coverage_gap() -> None:
    """Verify dated aliases (FB->META), multi-class distinct IDs, re-entry, and explicit coverage bounds."""
    assert make_security_id("equity", "GOOG") != make_security_id("equity", "GOOGL")

    csv_text = "\n".join(
        [
            "date,tickers",
            '2022-01-03,"FB,AAPL,GOOG,GOOGL,EXIT1"',
            '2022-06-10,"META,AAPL,GOOG,GOOGL"',
            '2022-09-01,"META,AAPL,GOOG,GOOGL,EXIT1"',
        ]
    )
    aliases = build_ticker_aliases_table()
    pit_df, meta = parse_fja_sp500_csv(csv_text, source_sha256="abc123", aliases_df=aliases)

    assert meta["coverage_start"] == "2022-01-03"
    assert meta["coverage_end"] == "2022-09-01"

    # FB -> META resolves into ONE continuous active interval for sec:eq:META
    meta_rows = pit_df.filter(pl.col("security_id") == "sec:eq:META")
    assert meta_rows.height == 1
    assert meta_rows["effective_start"][0] == date(2022, 1, 3)
    assert meta_rows["effective_end"][0] == date(2022, 9, 1)

    # EXIT1 left on 2022-06-10 (closed 2022-06-09) and re-entered 2022-09-01 -> 2 intervals
    exit_rows = pit_df.filter(pl.col("symbol") == "EXIT1").sort("effective_start")
    assert exit_rows.height == 2
    assert exit_rows["effective_end"][0] == date(2022, 6, 9)
    assert exit_rows["effective_start"][1] == date(2022, 9, 1)

    # Active query inside coverage vs explicit post-coverage gap
    active_jul, status_jul = active_sp500_members_on_date(pit_df, date(2022, 7, 1))
    assert status_jul == "covered"
    assert "sec:eq:META" in active_jul
    assert "sec:eq:EXIT1" not in active_jul

    active_after, status_after = active_sp500_members_on_date(pit_df, date(2022, 10, 1))
    assert status_after == "after_coverage_end_gap"
    assert active_after == set()


def test_custom_tickers_excluded_from_sp500_member_and_eligible_baskets(
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    """Non-S&P 500 custom watchlist stocks must NEVER contaminate S&P 500 ranks or EW benchmarks."""
    universe, prices, _ = synthetic_market
    # Mark EQ00..EQ04 as non-S&P 500 custom watchlist tickers
    uni_flagged = universe.with_columns(
        pl.when(pl.col("symbol").is_in(["EQ00", "EQ01", "EQ02", "EQ03", "EQ04"]))
        .then(False)
        .when(pl.col("asset_class") == "equity")
        .then(True)
        .otherwise(False)
        .alias("is_sp500_current"),
        pl.col("symbol").is_in(["EQ00", "EQ01", "EQ02", "EQ03", "EQ04"]).alias("is_custom_watchlist"),
    )

    feats = compute_features(prices, uni_flagged, test_config.features)
    latest = feats["date"].max()
    custom_rows = feats.filter(
        (pl.col("date") == latest) & pl.col("symbol").is_in(["EQ00", "EQ01", "EQ02"])
    )
    assert custom_rows["is_sp500_member"].to_list() == [False, False, False]
    assert custom_rows["is_eligible"].to_list() == [False, False, False]
    assert custom_rows["score_rank"].null_count() == 3


def test_partial_refresh_blocked_and_split_as_traded_reconstruction(tmp_path: Path) -> None:
    """Partial provider outage must raise PartialRefreshError without overwriting existing valid Parquet."""
    # 1. Verify 10-for-1 split reversal math
    splits = np.array([0.0, 0.0, 10.0, 0.0])
    adj_closes = np.array([15.0, 16.0, 160.0, 165.0])  # pre-split Yahoo closes divided by 10
    reconstructed = _reconstruct_as_traded_close(adj_closes, splits)
    assert np.allclose(reconstructed, np.array([150.0, 160.0, 160.0, 165.0]))

    # 2. Seed valid curated daily_prices.parquet with 4 symbols
    store = LakehouseStore(
        PathsConfig(
            raw_dir=tmp_path / "raw",
            curated_dir=tmp_path / "curated",
            features_dir=tmp_path / "features",
            runs_dir=tmp_path / "runs",
        )
    )
    store.ensure_dirs()
    ts = datetime(2025, 1, 1, tzinfo=UTC)
    seed_rows = [
        {
            "date": date(2025, 1, 2),
            "symbol": s,
            "security_id": make_security_id("equity", s),
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "adj_close": 100.0,
            "as_traded_close_est": 100.0,
            "dividends": 0.0,
            "stock_splits": 0.0,
            "volume": 1000,
            "price_basis": "yahoo_split_adj_close|yahoo_total_return_adj_close",
            "provider": "mock",
            "ingested_at": ts,
        }
        for s in ("AAA", "BBB", "CCC", "DDD")
    ]
    store.write_parquet_atomic(pl.DataFrame(seed_rows, schema=PRICE_SCHEMA), store.daily_prices_path)

    class BrokenPartialProvider:
        name = "broken"

        def fetch_daily_prices(self, symbols, start_date, end_date=None, progress_cb=None):
            # Returns only 1 of 4 symbols (25% < 85% threshold)
            return pl.DataFrame(
                [seed_rows[0], {**seed_rows[0], "date": date(2025, 1, 3)}], schema=PRICE_SCHEMA
            )

    cfg = IngestConfig(min_symbol_coverage_ratio=0.85)
    with pytest.raises(PartialRefreshError):
        ingest_prices(
            symbols=["AAA", "BBB", "CCC", "DDD"],
            cfg=cfg,
            store=store,
            provider=BrokenPartialProvider(),
        )
    # Existing valid 4 symbols remain completely intact!
    assert pl.read_parquet(store.daily_prices_path).select("symbol").n_unique() == 4

    # When allow_partial=True, merge preserves BBB, CCC, DDD while adding AAA's new bar!
    merged, summary = ingest_prices(
        symbols=["AAA", "BBB", "CCC", "DDD"],
        cfg=cfg,
        store=store,
        provider=BrokenPartialProvider(),
        allow_partial=True,
    )
    assert summary.preserved_from_existing_symbols == 3
    assert merged.select("symbol").n_unique() == 4
    assert merged.height == 5

    class RestatedProvider(BrokenPartialProvider):
        def fetch_daily_prices(self, symbols, start_date, end_date=None, progress_cb=None):
            rows = [
                {**seed_rows[0], "date": date(2025, 1, day), "adj_close": 50.0}
                for day in ((2, 3, 6) if start_date == "2025-01-02" else (3, 6))
            ]
            return pl.DataFrame(rows, schema=PRICE_SCHEMA)

    merged, _ = ingest_prices(
        ["AAA", "BBB", "OLD"], cfg, store, provider=RestatedProvider(),
        start_date="2025-01-03", required_symbols=["AAA"],
    )
    assert merged.filter(pl.col("symbol") == "AAA")["adj_close"].to_list() == [50.0] * 3

    with pytest.raises(PartialRefreshError, match="Missing benchmarks"):
        ingest_prices(
            ["AAA", "SPY", "OLD"], cfg, store, provider=RestatedProvider(),
            required_symbols=["AAA"], benchmark_symbols=["SPY"], replace_existing=True,
        )
    assert pl.read_parquet(store.daily_prices_path).equals(merged)

    class IncrementalProvider:
        def __init__(self):
            self.calls = []

        def fetch_daily_prices(self, symbols, start_date, end_date=None, progress_cb=None):
            self.calls.append((symbols, start_date, end_date))
            rows = [
                {**seed_rows[0], "symbol": symbol, "date": date(2025, 1, 7), "adj_close": 50.0}
                for symbol in symbols
            ]
            if "AAA" in symbols:
                rows.append({**seed_rows[0], "date": date(2025, 1, 6), "adj_close": 50.0})
            return pl.DataFrame(rows, schema=PRICE_SCHEMA)

    provider = IncrementalProvider()
    end_session = date(2025, 1, 7)
    incremental, _ = ingest_prices(
        ["AAA", "NEW"], cfg, store, provider=provider, through_session=end_session, benchmark_symbols=["AAA"],
    )
    assert provider.calls == [
        (["AAA"], "2024-12-23", "2025-01-08"),
        (["NEW"], cfg.start_date, "2025-01-08"),
    ]
    assert incremental.height == merged.height + 2
    identity = store.daily_prices_path.stat().st_ino
    again, _ = ingest_prices(
        ["AAA", "NEW"], cfg, store, provider=provider, through_session=end_session, benchmark_symbols=["AAA"],
    )
    assert store.daily_prices_path.stat().st_ino == identity
    assert again.equals(incremental)

    with pytest.raises(PartialRefreshError, match="only 1/2"):
        ingest_prices(
            ["AAA", "NEW"], cfg, store, provider=BrokenPartialProvider(), through_session=end_session,
        )
    assert store.daily_prices_path.stat().st_ino == identity

    old_mark = {**seed_rows[0], "date": date(2024, 11, 28), "adj_close": 50.0}
    store.write_parquet_atomic(
        pl.concat([incremental, pl.DataFrame([old_mark], schema=PRICE_SCHEMA)]), store.daily_prices_path
    )

    class ChangedAdjustmentProvider:
        def fetch_daily_prices(self, symbols, start_date, end_date=None, progress_cb=None):
            days = [date(2025, 1, day) for day in (2, 3, 6, 7, 8, 9)]
            if start_date == "2024-11-28":
                days.append(old_mark["date"])
            return pl.DataFrame(
                [{**seed_rows[0], "date": day, "adj_close": 25.0} for day in days], schema=PRICE_SCHEMA
            )

    rechecked = []
    restated, _ = ingest_prices(
        ["AAA"], cfg, store, provider=ChangedAdjustmentProvider(),
        through_session=date(2025, 1, 8), recheck_cb=rechecked.append,
    )
    series = restated.filter(pl.col("symbol") == "AAA")
    assert rechecked == [1]
    assert series["date"].max() == date(2025, 1, 8)
    assert series["adj_close"].to_list() == [25.0] * 6


def test_ml_candidates_separated_from_labels_and_no_oos_rule_fallback(
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    """Delisting mid-month must NOT drop a stock from signal-date ML candidates; missing ML never falls back."""
    universe, prices, _ = synthetic_market
    all_dates = prices.select("date").unique().sort("date")["date"].to_list()

    # Truncate EQ00 strictly mid-way through a late month (so it has signal_date & exec_start, NO exec_end!)
    delist_cutoff = all_dates[410]
    prices_delisted = prices.filter(
        ~((pl.col("symbol") == "EQ00") & (pl.col("date") > delist_cutoff))
    )

    feats = compute_features(prices_delisted, universe, test_config.features)
    samples, _ = build_monthly_ml_samples(feats, prices_delisted, test_config)

    # Locate the monthly sample whose (exec_start <= delist_cutoff < exec_end)
    spanning = [s for s in samples if s.exec_start <= delist_cutoff < s.exec_end]
    assert len(spanning) == 1
    s = spanning[0]
    # EQ00 MUST still be in causal candidate_symbols, yet absent from labeled_indices!
    assert "EQ00" in s.candidate_symbols
    eq00_idx = s.candidate_symbols.index("EQ00")
    assert eq00_idx not in set(s.labeled_indices.tolist())

    delayed_exit = pl.DataFrame({
        "symbol": ["EQ00"], "exit_date": [all_dates[450]], "exit_return": [-0.25],
    })
    delayed, _ = build_monthly_ml_samples(
        feats, prices_delisted, test_config, corporate_exits=delayed_exit
    )
    same_period = next(sample for sample in delayed if sample.signal_date == s.signal_date)
    assert same_period.exec_end < all_dates[450]
    assert eq00_idx not in set(same_period.labeled_indices.tolist())

    # Strict OOS scoring: missing ML predictions MUST become null, NEVER fall back to rule composite_score
    oos_d = s.signal_date
    partial_preds = [
        {"date": oos_d, "symbol": sym, "ml_score": 0.5}
        for sym in s.candidate_symbols
        if sym != "EQ00"
    ]
    scored, missing_cnt = _apply_ml_scores_to_features(feats, partial_preds, strict_from_date=oos_d)
    assert missing_cnt == 1
    eq00_oos_score = scored.filter(
        (pl.col("date") == oos_d) & (pl.col("symbol") == "EQ00")
    )["composite_score"][0]
    assert eq00_oos_score is None


def test_simulator_explicit_halts_corporate_exits_unresolved_exits_and_manifest(
    tmp_path: Path,
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    """Verify temporary halt tracking, unresolved exit surfacing, corporate exit proceeds, and manifest."""
    universe, prices, rf = synthetic_market
    all_dates = prices.select("date").unique().sort("date")["date"].to_list()

    # 1. Remove 2 middle bars of EQ01 (temporary halt) and permanently delist top-ranked EQ00 mid-backtest
    halt_dates = [all_dates[340], all_dates[341]]
    delist_last_bar = all_dates[370]

    prices_events = prices.filter(
        ~((pl.col("symbol") == "EQ01") & pl.col("date").is_in(halt_dates))
        & ~((pl.col("symbol") == "EQ00") & (pl.col("date") > delist_last_bar))
    )
    feats = compute_features(prices_events, universe, test_config.features)

    # Run without corporate_exits -> EQ00 must appear in unresolved_exits & halt logged!
    res_unres = run_backtest(feats, prices_events, test_config, risk_free=rf)
    assert res_unres.audit.unresolved_exits_count >= 1
    assert "EQ00" in res_unres.unresolved_exits["symbol"].to_list()
    assert res_unres.audit.halt_events_count >= 1
    assert (
        res_unres.audit.buy_cagr_if_unresolved_minus_100pct
        < res_unres.metrics["stock_buy_ideas"].cagr
    )

    # Run WITH explicit corporate_exits record for EQ00 (-25% merger/delisting proceeds)
    corp_exits = pl.DataFrame(
        [
            {
                "symbol": "EQ00",
                "exit_date": delist_last_bar,
                "exit_return": -0.25,
                "exit_type": "delisting_proceeds",
            }
        ]
    )
    res_resolved = run_backtest(
        feats, prices_events, test_config, risk_free=rf, corporate_exits=corp_exits
    )
    assert res_resolved.audit.resolved_exits_count >= 1
    assert res_resolved.audit.unresolved_exits_count == 0
    assert (
        res_resolved.metrics["stock_buy_ideas"].total_return
        < res_unres.metrics["stock_buy_ideas"].total_return
    )

    # Verify manifest + data health report generation
    store = LakehouseStore(
        PathsConfig(
            raw_dir=tmp_path / "raw",
            curated_dir=tmp_path / "curated",
            features_dir=tmp_path / "features",
            runs_dir=tmp_path / "runs",
        )
    )
    store.ensure_dirs()
    store.write_parquet_atomic(universe, store.universe_path)
    store.write_parquet_atomic(prices_events, store.daily_prices_path)

    run_dir = save_backtest_artifacts(res_unres, test_config, store)
    assert (run_dir / "run_manifest.json").exists()
    assert (run_dir / "unresolved_exits.csv").exists()
    assert (run_dir / "sector_attribution.csv").exists()

    health = generate_data_health_report(store)
    assert health.price_symbols == 37
    assert health.duplicate_price_keys == 0

def test_recycled_ticker_and_simultaneous_merger_constituents() -> None:
    csv_text = (
        'date,tickers\n2015-01-07,"HRS,LLL,SNDK"\n'
        '2019-06-28,"HRS,LLL"\n2019-07-01,LHX\n2025-11-28,"LHX,SNDK"\n'
    )
    membership, _ = parse_fja_sp500_csv(csv_text, "test")
    early, _ = active_sp500_members_on_date(membership, date(2015, 1, 7))
    assert early == {"sec:eq:LHX", "sec:eq:LLL", "sec:eq:SNDK@2016"}
    late, _ = active_sp500_members_on_date(membership, date(2025, 11, 28))
    assert late == {"sec:eq:LHX", "sec:eq:SNDK"}

    with pytest.raises(ValueError, match="resolve to the same security"):
        parse_fja_sp500_csv('date,tickers\n2015-01-07,"FB,META"\n', "test")


def test_execution_schedule_and_delayed_cash_settlement() -> None:
    dates = [date(2025, 1, 31), date(2025, 2, 3), date(2025, 2, 18), date(2025, 2, 28), date(2025, 3, 3)]
    assert _monthly_execution_schedule(dates, dates[0], dates[2], 1) == [(dates[0], dates[1])]
    assert _monthly_execution_schedule(dates, dates[0], dates[3], 1) == [(dates[0], dates[1])]

    target, cash = _lock_untradeable_weights({"A": 0.4}, {"B": 1.0}, 0.0, {"B"})
    assert target == {"A": 0.4, "B": 0.6}
    assert cash == 0
    daily, open_weights, _, _, resolved = _simulate_holding_period(
        {"A": 1.0}, 0.0, dates[0], dates[1:], {}, {"A": dates[0]},
        {"A": (dates[3], -0.25, "merger")}, {dates[4]: 0.1}, 0.0, 0.0, 0.0, True,
    )
    assert daily == [0.0, 0.0, -0.25, 0.1]
    assert open_weights == {}
    assert resolved == 1
