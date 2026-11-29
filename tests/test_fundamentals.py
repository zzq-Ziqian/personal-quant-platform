"""Tests for SEC EDGAR point-in-time TTM math, amendment zero-leakage, and sector caps."""

from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
from polars.testing import assert_frame_equal

from quant_platform.config import PlatformConfig
from quant_platform.features.momentum import compute_features
from quant_platform.ingest.fundamentals import (
    PIT_FUNDAMENTALS_SCHEMA,
    build_pit_series_for_company,
    extract_facts_from_companyfacts,
)
from quant_platform.signals.generator import generate_signals


def _sample_companyfacts_payload() -> dict:
    """Synthetic SEC EDGAR companyfacts payload covering FY2022, FY2023, Q1/Q2 2024, and a 10-K/A."""
    return {
        "cik": 999999,
        "entityName": "Test PIT Corp",
        "facts": {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            {"end": "2023-12-31", "val": 1000.0, "form": "10-K", "filed": "2024-02-15"},
                            {"end": "2024-03-31", "val": 1050.0, "form": "10-Q", "filed": "2024-05-01"},
                            {"end": "2024-06-30", "val": 1100.0, "form": "10-Q", "filed": "2024-08-01"},
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            # Original FY2023 10-K filed 2024-02-15: op_inc = 200
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "val": 200.0,
                                "form": "10-K",
                                "filed": "2024-02-15",
                            },
                            # Q1 2024 10-Q (filed 2024-05-01): TTM = 200 + 70 - 50 = 220
                            {
                                "start": "2023-01-01",
                                "end": "2023-03-31",
                                "val": 50.0,
                                "form": "10-Q",
                                "filed": "2024-05-01",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-03-31",
                                "val": 70.0,
                                "form": "10-Q",
                                "filed": "2024-05-01",
                            },
                            # 10-K/A filed 2024-06-15 restating FY2023 op_inc from 200 down to 160!
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "val": 160.0,
                                "form": "10-K/A",
                                "filed": "2024-06-15",
                            },
                            # Q2 2024 10-Q (6M YTD) filed 2024-08-01: 6M 2024 = 150, 6M 2023 = 100
                            # With restated FY2023=160 -> TTM = 160 + 150 - 100 = 210
                            {
                                "start": "2023-01-01",
                                "end": "2023-06-30",
                                "val": 100.0,
                                "form": "10-Q",
                                "filed": "2024-08-01",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-06-30",
                                "val": 150.0,
                                "form": "10-Q",
                                "filed": "2024-08-01",
                            },
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "val": 120.0,
                                "form": "10-K",
                                "filed": "2024-02-15",
                            }
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "val": 180.0,
                                "form": "10-K",
                                "filed": "2024-02-15",
                            }
                        ]
                    }
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "val": 30.0,
                                "form": "10-K",
                                "filed": "2024-02-15",
                            }
                        ]
                    }
                },
            }
        },
    }


def test_pit_ttm_and_amendment_zero_leakage() -> None:
    """Restatements filed later must NEVER alter earlier PIT snapshots; YTD TTM math is exact."""
    facts = extract_facts_from_companyfacts(_sample_companyfacts_payload())
    rows = build_pit_series_for_company(
        symbol="TEST",
        cik10="0000999999",
        facts=facts,
        min_filed_date=date(2024, 1, 1),
        filing_lag_days=1,
    )
    by_filed = {r["filed_date"]: r for r in rows}

    # 2024-02-15: Original 10-K (must NOT see 2024-06-15 amendment!)
    r_fy = by_filed[date(2024, 2, 15)]
    assert r_fy["available_date"] == date(2024, 2, 16)
    assert r_fy["operating_income_ttm"] == 200.0
    assert abs(r_fy["op_profitability"] - 0.20) < 1e-12
    assert abs(r_fy["fcf_to_assets"] - 0.15) < 1e-12  # (180 - 30) / 1000
    assert abs(r_fy["accruals_quality"] - 0.06) < 1e-12  # (180 - 120) / 1000

    # 2024-05-01: Q1 2024 TTM = original FY(200) + Q1_24(70) - Q1_23(50) = 220 (still pre-amendment!)
    r_q1 = by_filed[date(2024, 5, 1)]
    assert r_q1["operating_income_ttm"] == 220.0
    assert abs(r_q1["op_profitability"] - (220.0 / 1050.0)) < 1e-12

    # 2024-06-15: 10-K/A restates FY2023 to 160 -> Q1 TTM now becomes 160 + 70 - 50 = 180
    r_amend = by_filed[date(2024, 6, 15)]
    assert r_amend["operating_income_ttm"] == 180.0

    # 2024-08-01: Q2 2024 6M YTD TTM = restated FY(160) + 6M_24(150) - 6M_23(100) = 210
    r_q2 = by_filed[date(2024, 8, 1)]
    assert r_q2["operating_income_ttm"] == 210.0
    assert abs(r_q2["op_profitability"] - (210.0 / 1100.0)) < 1e-12


def test_features_pit_fundamental_zero_leakage_and_sector_cap(
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    """Adding/mutating SEC filings filed after cutoff T must not change features <= T; sector cap holds."""
    universe, prices, rf = synthetic_market
    dates = prices.select("date").unique().sort("date")["date"].to_list()
    cutoff = dates[320]
    ts = datetime(2025, 1, 1, tzinfo=UTC)

    # Enable fundamental weights + strict sector cap of 2 per sector
    cfg = test_config.model_copy(deep=True)
    cfg.features.composite_weights.op_profitability = 0.25
    cfg.features.composite_weights.fcf_to_assets = 0.15
    cfg.features.composite_weights.accruals_quality = 0.10
    cfg.signals.stock_buy_top_n = 8
    cfg.signals.max_stocks_per_sector = 2

    # Create PIT fundamental snapshots before cutoff and after cutoff
    pit_rows_base = []
    for i in range(30):
        sym = f"EQ{i:02d}"
        prof = 0.25 - i * 0.006
        fcf_a = 0.18 - i * 0.005
        acc_q = 0.08 - i * 0.002
        for f_d in (dates[100], dates[260]):
            pit_rows_base.append(
                {
                    "symbol": sym,
                    "cik": f"{i:010d}",
                    "filed_date": f_d,
                    "available_date": f_d,
                    "period_end": f_d,
                    "revenue_ttm": 1000.0,
                    "gross_profit_ttm": 500.0,
                    "operating_income_ttm": prof * 1000.0,
                    "net_income_ttm": 100.0,
                    "ocf_ttm": (100.0 + acc_q * 1000.0),
                    "capex_ttm": 40.0,
                    "fcf_ttm": fcf_a * 1000.0,
                    "total_assets": 1000.0,
                    "stockholders_equity": 500.0,
                    "op_profitability": prof,
                    "gross_profitability": 0.5,
                    "fcf_to_assets": fcf_a,
                    "accruals_quality": acc_q,
                    "rev_growth_yoy": 0.12 - i * 0.004,
                    "delta_op_profitability": 0.02 - i * 0.001,
                    "delta_fcf_to_assets": 0.01,
                    "source": "synthetic",
                    "ingested_at": ts,
                }
            )

    pit_base = pl.DataFrame(pit_rows_base, schema=PIT_FUNDAMENTALS_SCHEMA)

    # Add huge extreme filings STRICTLY AFTER cutoff
    pit_future = pit_base.with_columns(
        pl.lit(dates[350]).alias("filed_date"),
        pl.lit(dates[350]).alias("available_date"),
        (pl.col("op_profitability") * -20.0).alias("op_profitability"),
        (pl.col("fcf_to_assets") * -20.0).alias("fcf_to_assets"),
    )
    pit_with_future = pl.concat([pit_base, pit_future], how="vertical")

    f_before = compute_features(prices, universe, cfg.features, pit_fundamentals=pit_base).filter(
        pl.col("date") <= cutoff
    )
    f_after = compute_features(prices, universe, cfg.features, pit_fundamentals=pit_with_future).filter(
        pl.col("date") <= cutoff
    )
    assert_frame_equal(f_before, f_after)

    # Sector cap check on signals
    f_full = compute_features(prices, universe, cfg.features, pit_fundamentals=pit_base)
    sig = generate_signals(f_full, cfg, risk_free=rf)
    assert sig.has_fundamentals is True
    sec_counts = sig.stock_buy_ideas.group_by("gics_sector").len()
    assert sec_counts["len"].max() <= 2
