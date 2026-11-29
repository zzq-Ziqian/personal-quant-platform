"""Tests for purged walk-forward ML cross-sectional ranker & zero look-ahead leakage."""

from __future__ import annotations

import polars as pl
from polars.testing import assert_frame_equal

from quant_platform.config import PlatformConfig
from quant_platform.features.momentum import compute_features
from quant_platform.models.ranker import run_walkforward_ml, score_dates_with_ml


def _ml_config(base: PlatformConfig, model_type: str = "ridge") -> PlatformConfig:
    cfg = base.model_copy(deep=True)
    cfg.ml.enabled = True
    cfg.ml.model_type = model_type  # type: ignore[assignment]
    cfg.ml.min_train_months = 6
    cfg.ml.holdout_start_date = "2023-07-01"
    cfg.ml.feature_columns = [
        "z_risk_adj_mom_12_1",
        "z_mom_12_1",
        "z_mom_6_1",
        "z_rev_1m",
        "z_low_vol_126d",
        "z_dist_sma_200",
        "z_drawdown_252d",
    ]
    return cfg


def test_walkforward_ml_ridge_and_hgb(
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    universe, prices, rf = synthetic_market
    feats = compute_features(prices, universe, test_config.features)

    for model_type in ("ridge", "hgb"):
        cfg = _ml_config(test_config, model_type=model_type)
        ml_res = run_walkforward_ml(feats, prices, cfg, risk_free=rf)
        assert ml_res.oos_months >= 2
        assert ml_res.feature_weights.height == len(cfg.ml.feature_columns)
        # On persistent synthetic drift data, ML Buy Ideas should beat ML Sell Ideas OOS
        assert (
            ml_res.full_oos_backtest.metrics["stock_buy_ideas"].cagr
            > ml_res.full_oos_backtest.metrics["stock_sell_ideas"].cagr
        )

    # Live scoring helper works on latest date
    latest_date = feats["date"].max()
    scored, weights = score_dates_with_ml(
        feats, prices, _ml_config(test_config, "ridge"), target_dates=[latest_date]
    )
    assert len(weights) == 7
    assert scored.filter((pl.col("date") == latest_date) & pl.col("is_eligible")).height > 0


def test_walkforward_ml_zero_future_leakage(
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    """Severely mutating prices strictly after cutoff T must NOT change ML scores on <= T."""
    universe, prices, rf = synthetic_market
    cfg = _ml_config(test_config, model_type="ridge")

    feats_clean = compute_features(prices, universe, cfg.features)
    res_clean = run_walkforward_ml(feats_clean, prices, cfg, risk_free=rf)

    # Pick an OOS signal date strictly before the final 3 months
    all_dates = prices.select("date").unique().sort("date")["date"].to_list()
    cutoff = all_dates[480]

    mutated_prices = prices.with_columns(
        pl.when(pl.col("date") > cutoff)
        .then(pl.col("adj_close") * 7.5)
        .otherwise(pl.col("adj_close"))
        .alias("adj_close"),
        pl.when(pl.col("date") > cutoff)
        .then(pl.col("close") * 7.5)
        .otherwise(pl.col("close"))
        .alias("close"),
    )
    feats_mut = compute_features(mutated_prices, universe, cfg.features)
    res_mut = run_walkforward_ml(feats_mut, mutated_prices, cfg, risk_free=rf)

    left = (
        res_clean.scored_features.filter(
            (pl.col("date") <= cutoff) & (pl.col("asset_class") == "equity")
        )
        .select(["date", "symbol", "composite_score", "score_rank"])
        .sort(["date", "symbol"])
    )
    right = (
        res_mut.scored_features.filter(
            (pl.col("date") <= cutoff) & (pl.col("asset_class") == "equity")
        )
        .select(["date", "symbol", "composite_score", "score_rank"])
        .sort(["date", "symbol"])
    )
    assert_frame_equal(left, right)
