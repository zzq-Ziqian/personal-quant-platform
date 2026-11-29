"""Offline unit tests for Layer 2 on-demand live crash scanner & single-ticker analyzer."""

from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl

from quant_platform.config import PlatformConfig, UniverseConfig
from quant_platform.live.insider import parse_form4_xml, summarize_insider_transactions
from quant_platform.live.provider import (
    MarketRegimeSnapshot,
    TickerEnrichment,
    _classify_regime,
)
from quant_platform.live.scanner import analyze_tickers, run_live_scan, scan_watchlist
from quant_platform.report.live_render import (
    render_live_scan_markdown,
    render_ticker_analysis_markdown,
    render_watchlist_markdown,
)


class MockLiveProvider:
    """Deterministic offline provider simulating a crash-day panic with mixed stock setups."""

    name = "mock_live"

    def fetch_market_regime(self, universe_cfg: UniverseConfig) -> MarketRegimeSnapshot:
        heatmap = pl.DataFrame(
            [
                {
                    "symbol": "XLK",
                    "sector_etf": "Technology",
                    "last_price": 210.0,
                    "day_chg_pct": -0.038,
                    "ret_5d": -0.065,
                    "ret_20d": 0.04,
                    "rsi_14": 31.0,
                    "rvol_20d": 2.4,
                },
                {
                    "symbol": "XLE",
                    "sector_etf": "Energy",
                    "last_price": 95.0,
                    "day_chg_pct": 0.012,
                    "ret_5d": 0.035,
                    "ret_20d": 0.09,
                    "rsi_14": 64.0,
                    "rvol_20d": 1.3,
                },
            ]
        )
        return MarketRegimeSnapshot(
            as_of_utc=datetime(2026, 11, 29, 16, 0, tzinfo=UTC),
            regime_label="PANIC / CRASH",
            spy_price=580.0,
            spy_day_chg=-0.031,
            spy_5d_chg=-0.058,
            qqq_day_chg=-0.042,
            iwm_day_chg=-0.035,
            vix=31.5,
            vix3m=27.8,
            vix_term_ratio=31.5 / 27.8,
            hyg_ief_5d_chg=-0.022,
            sgov_price=100.5,
            sector_heatmap=heatmap,
        )

    def fetch_recent_daily_snapshot(self, symbols: list[str], period: str = "3mo") -> pl.DataFrame:
        specs = {
            # High-quality stock caught in panic selloff (ideal Quality Dip-Buy!)
            "QUALDIP": (140.0, -0.075, -0.11, -0.08, 26.0, 3.1, -0.08, -0.15),
            # Falling knife: weak quality + negative revisions + selloff (must NOT beat QUALDIP!)
            "KNIFE": (40.0, -0.085, -0.14, -0.22, 24.0, 2.8, -0.12, -0.35),
            # Strong trend + sector leader + positive revisions
            "LEADER": (220.0, 0.018, 0.045, 0.12, 65.0, 1.5, 0.05, -0.01),
            # ETF test (no estimates)
            "SPY": (580.0, -0.031, -0.058, -0.04, 34.0, 2.1, -0.04, -0.06),
        }
        rows = []
        for sym in symbols:
            if sym not in specs:
                continue
            px, d1, d5, d20, rsi, rvol, s20, dd60 = specs[sym]
            rows.append(
                {
                    "symbol": sym,
                    "live_date": date(2026, 11, 29),
                    "last_price": px,
                    "day_chg_pct": d1,
                    "ret_5d": d5,
                    "ret_20d": d20,
                    "rsi_14": rsi,
                    "rvol_20d": rvol,
                    "dist_sma_20": s20,
                    "drawdown_60d": dd60,
                    "last_volume": 10_000_000,
                }
            )
        return pl.DataFrame(rows)

    def fetch_enrichments(
        self,
        symbols: list[str],
        etf_symbols: set[str],
        spot_prices: dict[str, float],
    ) -> dict[str, TickerEnrichment]:
        out: dict[str, TickerEnrichment] = {}
        for sym in symbols:
            if sym == "QUALDIP":
                out[sym] = TickerEnrichment(
                    symbol=sym,
                    intraday_last=139.5,
                    intraday_vwap=142.5,
                    dist_vwap_pct=-0.021,
                    intraday_range_pos=0.15,
                    intraday_rvol=3.2,
                    opt_expiry="2026-12-18",
                    atm_iv=0.62,
                    pc_vol_ratio=1.35,
                    pc_oi_ratio=1.10,
                    put_call_skew=0.11,
                    total_opt_volume=180_000,
                    unusual_vol_oi=4.5,
                    top_unusual_contract="2026-12-18 PUT $130 (vol 12,000, 4.5x OI)",
                    forward_pe=18.5,
                    ev_to_ebitda=14.2,
                    short_pct_float=0.02,
                    eps_rev_up_30d=6,
                    eps_rev_down_30d=0,
                    eps_rev_net_30d=6,
                    eps_growth_next_y=0.22,
                    target_mean=190.0,
                    target_upside_pct=0.36,
                    next_earnings_date=date(2026, 12, 8),
                    days_to_earnings=9,
                )
            elif sym == "KNIFE":
                out[sym] = TickerEnrichment(
                    symbol=sym,
                    intraday_last=39.5,
                    intraday_vwap=41.0,
                    dist_vwap_pct=-0.036,
                    intraday_rvol=2.9,
                    opt_expiry="2026-12-18",
                    atm_iv=0.75,
                    pc_vol_ratio=1.85,
                    put_call_skew=0.14,
                    forward_pe=35.0,
                    eps_rev_up_30d=0,
                    eps_rev_down_30d=8,
                    eps_rev_net_30d=-8,
                    target_mean=42.0,
                    target_upside_pct=0.06,
                )
            elif sym == "LEADER":
                out[sym] = TickerEnrichment(
                    symbol=sym,
                    intraday_last=221.0,
                    intraday_vwap=218.5,
                    dist_vwap_pct=0.011,
                    intraday_rvol=1.6,
                    opt_expiry="2026-12-18",
                    atm_iv=0.28,
                    pc_vol_ratio=0.52,
                    put_call_skew=0.02,
                    forward_pe=15.0,
                    eps_rev_up_30d=7,
                    eps_rev_down_30d=1,
                    eps_rev_net_30d=6,
                    eps_growth_next_y=0.18,
                    target_mean=255.0,
                    target_upside_pct=0.15,
                )
            else:
                # ETF: options + intraday only, no estimates
                out[sym] = TickerEnrichment(
                    symbol=sym,
                    intraday_last=spot_prices.get(sym, 580.0),
                    intraday_vwap=584.0,
                    dist_vwap_pct=-0.007,
                    intraday_rvol=2.1,
                    opt_expiry="2026-12-18",
                    atm_iv=0.29,
                    pc_vol_ratio=1.45,
                    put_call_skew=0.09,
                )
        return out


def _mock_features() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "date": date(2026, 11, 27),
                "symbol": "QUALDIP",
                "security_name": "Quality Dip Corp",
                "gics_sector": "Information Technology",
                "asset_class": "equity",
                "mom_12_1": 0.25,
                "vol_63d": 0.34,
                "vol_126d": 0.32,
                "dist_sma_200": 0.04,
                "drawdown_252d": -0.15,
                "op_profitability": 0.28,
                "gross_profitability": 0.55,
                "fcf_to_assets": 0.22,
                "accruals_quality": 0.08,
                "rev_growth_yoy": 0.24,
                "quality_composite": 1.65,
                "composite_score": 1.1,
                "score_rank": 12,
                "filed_date": date(2026, 11, 1),
            },
            {
                "date": date(2026, 11, 27),
                "symbol": "KNIFE",
                "security_name": "Falling Knife Inc",
                "gics_sector": "Information Technology",
                "asset_class": "equity",
                "mom_12_1": -0.38,
                "vol_63d": 0.55,
                "vol_126d": 0.52,
                "dist_sma_200": -0.24,
                "drawdown_252d": -0.45,
                "op_profitability": -0.04,
                "gross_profitability": 0.15,
                "fcf_to_assets": -0.09,
                "accruals_quality": -0.06,
                "rev_growth_yoy": -0.12,
                "quality_composite": -1.45,
                "composite_score": -1.3,
                "score_rank": 495,
                "filed_date": date(2026, 11, 1),
            },
            {
                "date": date(2026, 11, 27),
                "symbol": "LEADER",
                "security_name": "Energy Leader Corp",
                "gics_sector": "Energy",
                "asset_class": "equity",
                "mom_12_1": 0.55,
                "vol_63d": 0.26,
                "vol_126d": 0.25,
                "dist_sma_200": 0.16,
                "drawdown_252d": -0.01,
                "op_profitability": 0.19,
                "gross_profitability": 0.40,
                "fcf_to_assets": 0.15,
                "accruals_quality": 0.06,
                "rev_growth_yoy": 0.15,
                "quality_composite": 1.10,
                "composite_score": 1.8,
                "score_rank": 2,
                "filed_date": date(2026, 11, 1),
            },
            {
                "date": date(2026, 11, 27),
                "symbol": "SPY",
                "security_name": "SPDR S&P 500 ETF",
                "gics_sector": "Index ETF",
                "asset_class": "index_etf",
                "mom_12_1": 0.15,
                "vol_63d": 0.16,
                "vol_126d": 0.17,
                "dist_sma_200": -0.01,
                "drawdown_252d": -0.06,
                "op_profitability": None,
                "gross_profitability": None,
                "fcf_to_assets": None,
                "accruals_quality": None,
                "rev_growth_yoy": None,
                "quality_composite": None,
                "composite_score": 0.4,
                "score_rank": 1,
                "filed_date": None,
            },
        ]
    )


def test_regime_classification() -> None:
    assert _classify_regime(32.0, 1.08, -0.03, -0.06, -0.02) == "PANIC / CRASH"
    assert _classify_regime(22.5, 0.99, -0.015, -0.02, -0.01) == "ELEVATED STRESS"
    assert _classify_regime(14.5, 0.88, 0.004, 0.012, 0.003) == "NORMAL / RISK-ON"


def test_live_crash_scanner_distinguishes_quality_dip_from_falling_knife() -> None:
    cfg = PlatformConfig()
    res = run_live_scan(
        cfg=cfg,
        features=_mock_features(),
        provider=MockLiveProvider(),
        shortlist_per_bucket=5,
        top_n=5,
    )

    assert res.regime.regime_label == "PANIC / CRASH"
    assert res.dip_buy_ideas["symbol"][0] == "QUALDIP"
    assert res.dip_buy_ideas["verdict"][0] == "BUY (QUALITY DIP)"
    assert "EARNINGS in 9d" in res.dip_buy_ideas["flags"][0]
    assert "IV/HV 1.82x" in res.dip_buy_ideas["flags"][0]

    assert res.momentum_buy_ideas["symbol"][0] == "LEADER"
    assert res.momentum_buy_ideas["verdict"][0] == "BUY (TREND + FLOW)"

    assert res.sell_alerts["symbol"][0] == "KNIFE"
    assert res.sell_alerts["verdict"][0] == "SELL / AVOID"

    md = render_live_scan_markdown(res)
    assert "PANIC / CRASH" in md
    assert "QUALDIP" in md


def test_analyze_tickers_handles_equities_and_etfs() -> None:
    cfg = PlatformConfig()
    res = analyze_tickers(
        tickers=["QUALDIP", "KNIFE", "SPY"],
        cfg=cfg,
        features=_mock_features(),
        provider=MockLiveProvider(),
    )
    verdicts = {r["symbol"]: r["verdict"] for r in res.dossiers.iter_rows(named=True)}
    assert verdicts["QUALDIP"] == "BUY (QUALITY DIP)"
    assert verdicts["KNIFE"] == "SELL / AVOID"
    assert "SPY" in verdicts

    md = render_ticker_analysis_markdown(res)
    assert "Individual Ticker Verdicts" in md
    assert "EPS rev +6" in md


def test_form4_xml_parsing_and_cluster_buy_summary() -> None:
    xml_buy_1 = """
    <ownershipDocument>
      <reportingOwner><reportingOwnerId><rptOwnerName>CEO Jane Doe</rptOwnerName></reportingOwnerId></reportingOwner>
      <nonDerivativeTable>
        <nonDerivativeTransaction>
          <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
          <transactionAmounts>
            <transactionShares><value>10000</value></transactionShares>
            <transactionPricePerShare><value>50.0</value></transactionPricePerShare>
          </transactionAmounts>
        </nonDerivativeTransaction>
        <nonDerivativeTransaction>
          <transactionCoding><transactionCode>A</transactionCode></transactionCoding>
          <transactionAmounts>
            <transactionShares><value>50000</value></transactionShares>
            <transactionPricePerShare><value>0</value></transactionPricePerShare>
          </transactionAmounts>
        </nonDerivativeTransaction>
      </nonDerivativeTable>
    </ownershipDocument>
    """
    xml_buy_2 = """
    <ownershipDocument>
      <reportingOwner><reportingOwnerId><rptOwnerName>CFO John Smith</rptOwnerName></reportingOwnerId></reportingOwner>
      <nonDerivativeTable>
        <nonDerivativeTransaction>
          <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
          <transactionAmounts>
            <transactionShares><value>5000</value></transactionShares>
            <transactionPricePerShare><value>52.0</value></transactionPricePerShare>
          </transactionAmounts>
        </nonDerivativeTransaction>
      </nonDerivativeTable>
    </ownershipDocument>
    """
    f1 = parse_form4_xml(xml_buy_1)
    f2 = parse_form4_xml(xml_buy_2)
    assert f1 == ("CEO Jane Doe", [("P", 500_000.0)])
    summary = summarize_insider_transactions([f1, f2])
    assert summary.insider_buyers_90d == 2
    assert summary.insider_buy_usd_90d == 760_000.0
    assert summary.insider_signal == "CLUSTER BUY"


def test_scan_watchlist_splits_holdings_and_watching() -> None:
    cfg = PlatformConfig()
    cfg.universe.watchlist = ["QUALDIP", "LEADER", "KNIFE", "SPY"]
    cfg.universe.positions = ["QUALDIP", "KNIFE"]

    res = scan_watchlist(
        cfg=cfg,
        features=_mock_features(),
        provider=MockLiveProvider(),
        include_insiders=False,
    )
    assert set(res.holdings["symbol"].to_list()) == {"QUALDIP", "KNIFE"}
    assert set(res.watching["symbol"].to_list()) == {"LEADER", "SPY"}
    md = render_watchlist_markdown(res)
    assert "Your Current Positions" in md
    assert "`QUALDIP` ★" in md
