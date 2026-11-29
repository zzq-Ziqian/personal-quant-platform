"""Tests for point-in-time causal integrity (zero look-ahead leakage) and feature math."""

from __future__ import annotations

import polars as pl
from polars.testing import assert_frame_equal

from quant_platform.config import PlatformConfig
from quant_platform.features.momentum import compute_features


def test_zero_lookahead_leakage(
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    """Mutating future prices after cutoff date T must NOT change any feature or rank on <= T."""
    universe, prices, _ = synthetic_market
    all_dates = prices.select("date").unique().sort("date")["date"].to_list()
    cutoff = all_dates[320]

    baseline = compute_features(prices, universe, test_config.features).filter(
        pl.col("date") <= cutoff
    )

    # Severely corrupt prices strictly AFTER cutoff
    mutated_prices = prices.with_columns(
        pl.when(pl.col("date") > cutoff)
        .then(pl.col("adj_close") * 9.5)
        .otherwise(pl.col("adj_close"))
        .alias("adj_close"),
        pl.when(pl.col("date") > cutoff)
        .then(pl.col("close") * 9.5)
        .otherwise(pl.col("close"))
        .alias("close"),
    )
    after_mutation = compute_features(mutated_prices, universe, test_config.features).filter(
        pl.col("date") <= cutoff
    )

    assert_frame_equal(baseline, after_mutation)


def test_eligibility_excludes_penny_and_illiquid_stocks(
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    universe, prices, _ = synthetic_market
    # Make EQ00 a penny stock ($2.00) and EQ01 illiquid (volume=10)
    modified = prices.with_columns(
        pl.when(pl.col("symbol") == "EQ00").then(2.0).otherwise(pl.col("close")).alias("close"),
        pl.when(pl.col("symbol") == "EQ01").then(10).otherwise(pl.col("volume")).alias("volume"),
    )

    feats = compute_features(modified, universe, test_config.features)
    latest = feats["date"].max()
    latest_rows = feats.filter((pl.col("date") == latest) & pl.col("symbol").is_in(["EQ00", "EQ01", "EQ02"]))
    status = {r["symbol"]: (r["is_eligible"], r["score_rank"]) for r in latest_rows.iter_rows(named=True)}

    assert status["EQ00"] == (False, None)
    assert status["EQ01"] == (False, None)
    assert status["EQ02"][0] is True
    assert status["EQ02"][1] is not None


def test_mom_12_1_matches_exact_formula(
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    universe, prices, _ = synthetic_market
    feats = compute_features(prices, universe, test_config.features)

    eq00 = feats.filter(pl.col("symbol") == "EQ00").sort("date")
    idx = 300
    expected = eq00["adj_close"][idx - 21] / eq00["adj_close"][idx - 252] - 1.0
    actual = eq00["mom_12_1"][idx]
    assert abs(actual - expected) < 1e-12
