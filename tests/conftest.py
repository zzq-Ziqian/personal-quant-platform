"""Shared synthetic market dataset fixtures for unit and PIT leakage tests."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from quant_platform.config import PlatformConfig


def _business_dates(start: date, n_days: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


@pytest.fixture()
def synthetic_market() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Generate 560 trading days of synthetic equities, index/sector ETFs, and SGOV cash."""
    dates = _business_dates(date(2022, 1, 3), 560)
    rng = np.random.default_rng(42)
    ingested = datetime(2025, 1, 1, tzinfo=UTC)

    universe_rows = []
    price_rows = []

    # 30 equities with distinct deterministic drifts so momentum ranking is clear
    sectors = ["Information Technology", "Financials", "Health Care", "Energy", "Industrials"]
    for i in range(30):
        sym = f"EQ{i:02d}"
        # Strong positive drift for low index, negative drift for high index
        daily_drift = (15 - i) * 0.00018
        daily_vol = 0.010 + (i % 5) * 0.002
        universe_rows.append(
            {
                "symbol": sym,
                "raw_symbol": sym,
                "security_name": f"Equity {i:02d} Corp",
                "gics_sector": sectors[i % len(sectors)],
                "gics_sub_industry": "Synthetic",
                "cik": f"{i:010d}",
                "asset_class": "equity",
                "as_of_date": dates[-1],
                "source": "synthetic",
                "ingested_at": ingested,
            }
        )
        rets = daily_drift + rng.normal(0.0, daily_vol, size=len(dates))
        px = 100.0 * np.cumprod(1.0 + rets)
        for d, p in zip(dates, px, strict=True):
            price_rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": float(p),
                    "high": float(p * 1.01),
                    "low": float(p * 0.99),
                    "close": float(p),
                    "adj_close": float(p),
                    "volume": 500_000,
                    "provider": "synthetic",
                    "ingested_at": ingested,
                }
            )

    # Index & sector ETFs (mix of clear uptrend and clear downtrend)
    etf_specs = [
        ("SPY", "SPDR S&P 500 ETF", "index_etf", 0.0008, 0.003),
        ("QQQ", "Invesco QQQ Trust", "index_etf", 0.0014, 0.003),
        ("IWM", "iShares Russell 2000", "index_etf", -0.0010, 0.004),
        ("XLK", "Tech Sector SPDR", "sector_etf", 0.0015, 0.003),
        ("XLF", "Financial Sector SPDR", "sector_etf", 0.0004, 0.003),
        ("XLE", "Energy Sector SPDR", "sector_etf", -0.0011, 0.004),
        ("SGOV", "iShares 0-3M Treasury", "cash_etf", 0.00018, 0.0001),
    ]
    for sym, name, asset_class, drift, vol in etf_specs:
        universe_rows.append(
            {
                "symbol": sym,
                "raw_symbol": sym,
                "security_name": name,
                "gics_sector": asset_class,
                "gics_sub_industry": asset_class,
                "cik": None,
                "asset_class": asset_class,
                "as_of_date": dates[-1],
                "source": "synthetic",
                "ingested_at": ingested,
            }
        )
        rets = drift + rng.normal(0.0, vol, size=len(dates))
        px = 100.0 * np.cumprod(1.0 + rets)
        for d, p in zip(dates, px, strict=True):
            price_rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": float(p),
                    "high": float(p * 1.005),
                    "low": float(p * 0.995),
                    "close": float(p),
                    "adj_close": float(p),
                    "volume": 2_000_000,
                    "provider": "synthetic",
                    "ingested_at": ingested,
                }
            )

    rf_rows = [
        {
            "date": d,
            "rf_annual_rate": 0.045,
            "rf_daily_return": (1.045 ** (1.0 / 252.0)) - 1.0,
            "source": "synthetic_rf",
            "ingested_at": ingested,
        }
        for d in dates
    ]

    return pl.DataFrame(universe_rows), pl.DataFrame(price_rows), pl.DataFrame(rf_rows)


@pytest.fixture()
def test_config() -> PlatformConfig:
    cfg = PlatformConfig()
    cfg.features.min_price = 5.0
    cfg.features.min_adv_20d = 1_000_000.0
    cfg.features.min_history_days = 252
    cfg.signals.stock_buy_top_n = 5
    cfg.signals.stock_sell_bottom_n = 5
    cfg.backtest.start_date = "2023-01-01"
    cfg.backtest.stock_top_n = 5
    cfg.backtest.hysteresis_hold_rank = 10
    cfg.backtest.etf_top_n = 2
    return cfg
