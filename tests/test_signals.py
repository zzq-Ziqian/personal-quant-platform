"""Tests for S&P 500 individual stock Buy/Sell ideas and Index/Sector ETF signals."""

from __future__ import annotations

import polars as pl

from quant_platform.config import PlatformConfig
from quant_platform.features.momentum import compute_features
from quant_platform.signals.generator import generate_signals


def test_generate_stock_and_etf_signals(
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    universe, prices, rf = synthetic_market
    feats = compute_features(prices, universe, test_config.features)

    report = generate_signals(feats, test_config, risk_free=rf)

    assert report.eligible_equity_count == 30
    assert report.prior_date is not None
    assert report.stock_buy_ideas.height == test_config.signals.stock_buy_top_n
    assert report.stock_sell_ideas.height == test_config.signals.stock_sell_bottom_n

    # High-drift EQ00..EQ09 should dominate BUY ideas; negative-drift EQ20..EQ29 should dominate SELL
    buy_syms = set(report.stock_buy_ideas["symbol"].to_list())
    sell_syms = set(report.stock_sell_ideas["symbol"].to_list())
    assert buy_syms.isdisjoint(sell_syms)
    assert all(int(s[2:]) < 15 for s in buy_syms)
    assert all(int(s[2:]) >= 15 for s in sell_syms)

    # Index ETF signals: strong uptrend QQQ -> BUY, downtrend IWM -> SELL
    idx_actions = {
        r["symbol"]: r["action"] for r in report.index_etf_ideas.iter_rows(named=True)
    }
    assert idx_actions["QQQ"] == "BUY"
    assert idx_actions["IWM"] == "SELL"

    # Sector ETF signals: strong XLK -> BUY, weak XLE -> SELL
    sec_actions = {
        r["symbol"]: r["action"] for r in report.sector_etf_ideas.iter_rows(named=True)
    }
    assert sec_actions["XLK"] == "BUY"
    assert sec_actions["XLE"] == "SELL"
