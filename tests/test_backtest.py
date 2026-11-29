"""Tests for walk-forward backtest execution lag, costs, SGOV cash, Rank IC, and quintiles."""

from __future__ import annotations

import polars as pl

from quant_platform.backtest.engine import run_backtest
from quant_platform.config import PlatformConfig
from quant_platform.features.momentum import compute_features


def test_backtest_validation_and_cost_drag(
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    universe, prices, rf = synthetic_market
    feats = compute_features(prices, universe, test_config.features)

    res_cost = run_backtest(feats, prices, test_config, risk_free=rf)

    zero_cost_cfg = test_config.model_copy(deep=True)
    zero_cost_cfg.backtest.cost_bps_per_side = 0.0
    res_free = run_backtest(feats, prices, zero_cost_cfg, risk_free=rf)

    assert res_cost.rebalance_count >= 5
    # On persistent drift synthetic data, Buy ideas should beat Sell ideas & EW universe
    assert res_cost.metrics["stock_buy_ideas"].cagr > res_cost.metrics["stock_sell_ideas"].cagr
    assert res_cost.metrics["stock_buy_ideas"].cagr > res_cost.metrics["ew_sp500"].cagr
    # Trading costs must strictly reduce net return when turnover > 0
    assert res_free.metrics["stock_buy_ideas"].total_return > res_cost.metrics["stock_buy_ideas"].total_return
    # Positive predictive Rank IC on momentum dataset
    assert res_cost.ic_stats.months >= 5
    assert res_cost.ic_stats.mean_ic > 0.1
    # Quintiles populated (Q1..Q5)
    assert res_cost.quintile_summary.height == 5


def test_cash_parking_when_no_equities_in_uptrend(
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    universe, prices, rf = synthetic_market
    feats = compute_features(prices, universe, test_config.features)

    # Force all equities to fail trend_up -> 100% parked in SGOV/cash
    bear_feats = feats.with_columns(
        pl.when(pl.col("asset_class") == "equity")
        .then(False)
        .otherwise(pl.col("trend_up"))
        .alias("trend_up")
    )
    res = run_backtest(bear_feats, prices, test_config, risk_free=rf)
    assert res.metrics["stock_buy_ideas"].avg_cash_weight == 1.0
    assert abs(
        res.metrics["stock_buy_ideas"].total_return - res.metrics["cash_sgov"].total_return
    ) < 1e-10
