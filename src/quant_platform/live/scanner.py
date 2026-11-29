"""Two-stage on-demand event/crash scanner and single-ticker tactical analyzer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from quant_platform.config import PlatformConfig
from quant_platform.ingest.universe import normalize_yahoo_symbol
from quant_platform.live.insider import InsiderSummary, SECForm4Client
from quant_platform.live.provider import (
    SECTOR_TO_ETF,
    LiveDataProvider,
    MarketRegimeSnapshot,
    TickerEnrichment,
    YFinanceLiveProvider,
)


@dataclass(frozen=True)
class WatchlistScanResult:
    as_of_utc: datetime
    regime: MarketRegimeSnapshot
    holdings: pl.DataFrame
    watching: pl.DataFrame
    all_dossiers: pl.DataFrame


@dataclass(frozen=True)
class LiveScanResult:
    as_of_utc: datetime
    regime: MarketRegimeSnapshot
    scanned_universe_count: int
    enriched_count: int
    dip_buy_ideas: pl.DataFrame
    momentum_buy_ideas: pl.DataFrame
    sell_alerts: pl.DataFrame
    enriched_snapshot: pl.DataFrame


@dataclass(frozen=True)
class TickerAnalysisResult:
    as_of_utc: datetime
    regime: MarketRegimeSnapshot
    dossiers: pl.DataFrame


def _clip(val: float | None, lo: float = -3.0, hi: float = 3.0) -> float:
    if val is None or not np.isfinite(val):
        return 0.0
    return float(max(lo, min(hi, val)))


def _load_structural_anchor(
    features: pl.DataFrame | None,
    universe: pl.DataFrame | None,
) -> pl.DataFrame:
    """Extract latest structural metrics per symbol from Layer 1 Parquet tables."""
    if features is not None and not features.is_empty():
        latest = (
            features.sort(["symbol", "date"])
            .group_by("symbol")
            .last()
        )
        keep = [
            c
            for c in (
                "symbol",
                "security_name",
                "gics_sector",
                "asset_class",
                "mom_12_1",
                "vol_63d",
                "vol_126d",
                "dist_sma_200",
                "drawdown_252d",
                "op_profitability",
                "gross_profitability",
                "fcf_to_assets",
                "accruals_quality",
                "rev_growth_yoy",
                "quality_composite",
                "composite_score",
                "score_rank",
                "filed_date",
            )
            if c in latest.columns
        ]
        return latest.select(keep)

    if universe is not None and not universe.is_empty():
        keep = [c for c in ("symbol", "security_name", "gics_sector", "asset_class") if c in universe.columns]
        return universe.select(keep).unique(subset=["symbol"], keep="first")

    return pl.DataFrame(schema={"symbol": pl.String})


def _build_flags(row: dict[str, Any]) -> str:
    flags: list[str] = []
    dte = row.get("days_to_earnings")
    if dte is not None and dte <= 14:
        flags.append(f"EARNINGS in {int(dte)}d")
    rev_net = row.get("eps_rev_net_30d")
    if rev_net is not None:
        if rev_net >= 3:
            flags.append(f"EPS rev +{int(rev_net)}")
        elif rev_net <= -3:
            flags.append(f"EPS rev {int(rev_net)}")
    iv_hv = row.get("iv_hv_ratio")
    if iv_hv is not None and iv_hv >= 1.35:
        flags.append(f"IV/HV {iv_hv:.2f}x")
    skew = row.get("put_call_skew")
    if skew is not None and skew >= 0.08:
        flags.append(f"Put skew +{skew * 100:.0f}pp")
    rvol = row.get("effective_rvol")
    if rvol is not None and rvol >= 1.8:
        flags.append(f"RVOL {rvol:.1f}x")
    short_pct = row.get("short_pct_float")
    if short_pct is not None and short_pct >= 0.08:
        flags.append(f"Short {short_pct * 100:.1f}%")
    ins_sig = row.get("insider_signal")
    if ins_sig in ("CLUSTER BUY", "INSIDER BUY"):
        buy_m = (row.get("insider_buy_usd_90d") or 0.0) / 1e6
        n_b = int(row.get("insider_buyers_90d") or 0)
        flags.append(f"{ins_sig} ({n_b} insiders, ${buy_m:.2f}M)")
    elif ins_sig == "HEAVY SELL":
        sell_m = (row.get("insider_sell_usd_90d") or 0.0) / 1e6
        n_s = int(row.get("insider_sellers_90d") or 0)
        flags.append(f"INSIDER SELL ({n_s} insiders, ${sell_m:.1f}M)")
    unusual = row.get("top_unusual_contract")
    if unusual:
        flags.append(f"Flow: {unusual}")
    return "; ".join(flags) if flags else "-"


def _score_enriched_row(row: dict[str, Any]) -> dict[str, Any]:
    """Compute transparent Dip-Buy, Trend-Buy, and Sell-Alert scores + verdicts for one symbol."""
    qual = _clip(row.get("quality_composite"), -2.5, 2.5)
    mom12 = _clip((row.get("mom_12_1") or 0.0) / 0.30, -2.5, 2.5)
    dist200 = row.get("dist_sma_200")
    above200 = (dist200 is not None and dist200 > 0)

    rsi = row.get("rsi_14")
    ret5 = row.get("ret_5d")
    day_chg = row.get("day_chg_pct")
    dist_vwap = row.get("dist_vwap_pct")
    eff_rvol = row.get("intraday_rvol") or row.get("rvol_20d")
    row["effective_rvol"] = eff_rvol

    vol63 = row.get("vol_63d")
    atm_iv = row.get("atm_iv")
    iv_hv = (atm_iv / vol63) if (atm_iv is not None and vol63 is not None and vol63 > 0.02) else None
    row["iv_hv_ratio"] = iv_hv

    rev_net = row.get("eps_rev_net_30d")
    if rev_net is None:
        rev_score = 0.0
    else:
        rev_score = _clip(rev_net / 5.0, -2.0, 2.0)

    upside = _clip((row.get("target_upside_pct") or 0.0) / 0.25, -1.5, 2.0)
    sec_5d = _clip((row.get("sector_etf_ret_5d") or 0.0) / 0.04, -2.0, 2.0)
    sec_20d = _clip((row.get("sector_etf_ret_20d") or 0.0) / 0.08, -2.0, 2.0)

    # Dislocation / oversold signal (5d shock, 20d drawdown, RSI-14, intraday VWAP)
    ret20 = row.get("ret_20d")
    oversold = 0.0
    if rsi is not None:
        oversold += _clip((48.0 - rsi) / 18.0, -1.5, 2.5)
    if ret5 is not None:
        oversold += _clip((-ret5) / 0.05, -0.75, 2.5)
    if ret20 is not None and ret20 < -0.05:
        oversold += _clip((-ret20) / 0.12, 0.0, 2.5)
    if dist_vwap is not None and dist_vwap < 0:
        oversold += _clip((-dist_vwap) / 0.02, 0.0, 1.0)
    oversold = _clip(oversold / 2.2, -1.5, 2.5)

    # Panic / capitulation confirmation (RVOL + IV/HV + put skew)
    panic = 0.0
    if eff_rvol is not None and eff_rvol > 1.0:
        panic += _clip((eff_rvol - 1.0) / 1.5, 0.0, 1.5)
    if iv_hv is not None and iv_hv > 1.1:
        panic += _clip((iv_hv - 1.1) / 0.5, 0.0, 1.5)
    skew = row.get("put_call_skew")
    if skew is not None and skew > 0.03:
        panic += _clip(skew / 0.12, 0.0, 1.0)
    panic = _clip(panic / 2.0, 0.0, 2.0)

    # Options bullish vs bearish flow
    pc_vol = row.get("pc_vol_ratio")
    if pc_vol is None:
        opt_flow_bull = 0.0
    elif pc_vol < 0.7:
        opt_flow_bull = 1.0
    elif pc_vol < 1.0:
        opt_flow_bull = 0.3
    elif pc_vol <= 1.35:
        opt_flow_bull = -0.3
    else:
        opt_flow_bull = -1.0

    # SEC Form 4 insider conviction bonus/penalty
    ins_sig = row.get("insider_signal")
    insider_bonus_map = {"CLUSTER BUY": 0.35, "INSIDER BUY": 0.20, "HEAVY SELL": -0.15}
    insider_bonus = insider_bonus_map.get(str(ins_sig), 0.0)

    # --- Playbook A: Quality Dislocation / Crash Dip-Buy Score ---
    # Penalizes falling knives whose analyst EPS revisions are actively negative
    knife_penalty = -0.8 if (rev_net is not None and rev_net <= -3) else 0.0
    dip_score = (
        0.35 * qual
        + 0.25 * (0.6 * rev_score + 0.4 * upside)
        + 0.25 * oversold
        + 0.15 * panic
        + knife_penalty
        + insider_bonus
    )

    # --- Playbook B: Trend + Revision + Sector Momentum + Flow Buy Score ---
    vwap_bull = _clip((dist_vwap or 0.0) / 0.015, -1.0, 1.0)
    trend_bonus = 0.4 if above200 else -0.6
    trend_score = (
        0.30 * mom12
        + 0.15 * (0.5 * sec_5d + 0.5 * sec_20d)
        + 0.20 * qual
        + 0.20 * rev_score
        + 0.15 * (0.5 * opt_flow_bull + 0.5 * vwap_bull)
        + trend_bonus
        + 0.5 * insider_bonus
    )

    # --- Playbook C: Live Sell / Breakdown Alert Score ---
    sell_pressure = 0.0
    if day_chg is not None and day_chg < 0:
        sell_pressure += _clip((-day_chg) / 0.03, 0.0, 1.5)
    if ret5 is not None and ret5 < 0:
        sell_pressure += _clip((-ret5) / 0.06, 0.0, 1.5)
    sell_score = (
        0.30 * (-qual)
        + 0.25 * (-rev_score)
        + 0.25 * (-mom12)
        + 0.20 * (0.5 * sell_pressure + 0.5 * (-opt_flow_bull))
        + (0.5 if not above200 else -0.4)
    )

    # Clear human-readable verdict
    if dip_score >= 0.75 and (rev_net is None or rev_net >= 0) and (qual >= 0.0) and oversold >= 0.35:
        verdict = "BUY (QUALITY DIP)"
    elif trend_score >= 0.90 and above200 and (rev_net is None or rev_net >= 0):
        verdict = "BUY (TREND + FLOW)"
    elif sell_score >= 0.85 and (not above200):
        verdict = "SELL / AVOID"
    elif dip_score >= 0.40 and oversold >= 0.35 and (rev_net is not None and rev_net < 0):
        verdict = "WAIT (FALLING ESTIMATES)"
    elif dip_score >= 0.45 and oversold >= 0.35:
        verdict = "WATCH DIP"
    else:
        verdict = "NEUTRAL / HOLD"

    row["dip_buy_score"] = round(float(dip_score), 3)
    row["trend_buy_score"] = round(float(trend_score), 3)
    row["sell_alert_score"] = round(float(sell_score), 3)
    row["verdict"] = verdict
    row["flags"] = _build_flags(row)
    return row


def _merge_enrichment(
    base_rows: list[dict[str, Any]],
    enrichments: dict[str, TickerEnrichment],
    sector_map: dict[str, dict[str, Any]],
    insiders: dict[str, InsiderSummary] | None = None,
    positions: set[str] | None = None,
) -> pl.DataFrame:
    ins_map = insiders or {}
    pos_set = positions or set()
    merged: list[dict[str, Any]] = []
    for base in base_rows:
        sym = str(base["symbol"])
        enr = enrichments.get(sym, TickerEnrichment(symbol=sym))
        row = {**base, **asdict(enr)}

        if sym in ins_map:
            ins = ins_map[sym]
            row["insider_buyers_90d"] = ins.insider_buyers_90d
            row["insider_buy_usd_90d"] = ins.insider_buy_usd_90d
            row["insider_sellers_90d"] = ins.insider_sellers_90d
            row["insider_sell_usd_90d"] = ins.insider_sell_usd_90d
            row["insider_signal"] = ins.insider_signal

        row["is_holding"] = sym in pos_set
        row["holding_tag"] = "HOLDING" if sym in pos_set else "WATCH"

        # Prefer freshest intraday price when available
        if row.get("intraday_last") is not None:
            row["last_price"] = row["intraday_last"]

        # Attach GICS sector ETF live momentum
        sec_name = str(row.get("gics_sector") or "")
        sec_etf = SECTOR_TO_ETF.get(sec_name)
        sec_info = sector_map.get(sec_etf, {}) if sec_etf else {}
        row["sector_etf"] = sec_etf
        row["sector_etf_ret_1d"] = sec_info.get("day_chg_pct")
        row["sector_etf_ret_5d"] = sec_info.get("ret_5d")
        row["sector_etf_ret_20d"] = sec_info.get("ret_20d")

        merged.append(_score_enriched_row(row))

    return pl.DataFrame(merged) if merged else pl.DataFrame()


def _fetch_insiders_if_enabled(
    symbols: list[str],
    etf_syms: set[str],
    universe: pl.DataFrame | None,
    cfg: PlatformConfig,
    include_insiders: bool,
) -> dict[str, InsiderSummary]:
    if not include_insiders:
        return {}
    known_ciks: dict[str, str] = {}
    if universe is not None and not universe.is_empty() and "cik" in universe.columns:
        for r in universe.select(["symbol", "cik"]).iter_rows(named=True):
            if r["cik"]:
                known_ciks[str(r["symbol"])] = str(r["cik"])
    client = SECForm4Client(
        raw_dir=cfg.paths.raw_dir,
        user_agent=cfg.ingest.edgar_user_agent,
        rate_limit_rps=cfg.ingest.edgar_rate_limit_rps,
    )
    return client.fetch_summaries(symbols=symbols, known_ciks=known_ciks, etf_symbols=etf_syms)


def run_live_scan(
    cfg: PlatformConfig,
    features: pl.DataFrame | None = None,
    universe: pl.DataFrame | None = None,
    provider: LiveDataProvider | None = None,
    extra_tickers: list[str] | None = None,
    shortlist_per_bucket: int = 12,
    top_n: int = 10,
    include_insiders: bool = True,
) -> LiveScanResult:
    """Run on-demand 2-stage live scan: fast S&P 500 screen -> options/intraday/estimates enrichment."""
    live = provider or YFinanceLiveProvider(batch_size=cfg.ingest.batch_size)
    as_of_utc = datetime.now(UTC)

    # 1. Live market regime & sector ETF heatmap
    regime = live.fetch_market_regime(cfg.universe)
    sector_map = (
        {str(r["symbol"]): r for r in regime.sector_heatmap.iter_rows(named=True)}
        if not regime.sector_heatmap.is_empty()
        else {}
    )

    # 2. Structural anchor from Layer 1 Parquet tables
    anchor = _load_structural_anchor(features, universe)
    eq_anchor = (
        anchor.filter(pl.col("asset_class") == "equity")
        if "asset_class" in anchor.columns
        else anchor
    )
    eq_symbols = eq_anchor["symbol"].to_list() if not eq_anchor.is_empty() else []
    extras = [normalize_yahoo_symbol(t) for t in (extra_tickers or [])]
    scan_symbols = sorted(set(eq_symbols + extras))

    # Stage 1: Fast batched daily/live snapshot across universe
    live_snap = live.fetch_recent_daily_snapshot(scan_symbols, period="3mo")
    if live_snap.is_empty():
        raise RuntimeError("Live Stage 1 price fetch returned 0 symbols.")

    stage1 = live_snap.join(anchor, on="symbol", how="left")
    if "asset_class" not in stage1.columns:
        stage1 = stage1.with_columns(pl.lit("equity").alias("asset_class"))
    if "quality_composite" not in stage1.columns:
        stage1 = stage1.with_columns(pl.lit(None, dtype=pl.Float64).alias("quality_composite"))
    if "mom_12_1" not in stage1.columns:
        stage1 = stage1.with_columns(pl.lit(None, dtype=pl.Float64).alias("mom_12_1"))
    if "dist_sma_200" not in stage1.columns:
        stage1 = stage1.with_columns(pl.lit(None, dtype=pl.Float64).alias("dist_sma_200"))

    # Stage 1 pre-scoring to select compact shortlist (~30-35 names) for deep Stage 2 calls
    stage1_scored = stage1.with_columns(
        (
            0.45 * pl.col("quality_composite").fill_null(0.0).clip(-2.5, 2.5)
            + 0.30 * (-pl.col("ret_5d").fill_null(0.0) / 0.05).clip(-1.5, 2.5)
            + 0.15 * ((50.0 - pl.col("rsi_14").fill_null(50.0)) / 20.0).clip(-1.5, 2.5)
            + 0.10 * ((pl.col("rvol_20d").fill_null(1.0) - 1.0) / 1.5).clip(0.0, 2.0)
        ).alias("_dip_pre"),
        (
            0.45 * (pl.col("mom_12_1").fill_null(0.0) / 0.30).clip(-2.5, 2.5)
            + 0.30 * pl.col("quality_composite").fill_null(0.0).clip(-2.5, 2.5)
            + 0.25 * (pl.col("dist_sma_200").fill_null(0.0) > 0).cast(pl.Float64)
        ).alias("_trend_pre"),
        (
            0.40 * (-pl.col("quality_composite").fill_null(0.0).clip(-2.5, 2.5))
            + 0.35 * (-pl.col("mom_12_1").fill_null(0.0) / 0.30).clip(-2.5, 2.5)
            + 0.25 * (-pl.col("ret_5d").fill_null(0.0) / 0.05).clip(-1.5, 2.5)
        ).alias("_sell_pre"),
    )

    # Prefer genuine pullbacks for Dip shortlist; fall back if calm market
    dip_pool = stage1_scored.filter(
        (pl.col("ret_5d").fill_null(0.0) <= -0.015) | (pl.col("rsi_14").fill_null(50.0) <= 45.0)
    )
    if dip_pool.height < shortlist_per_bucket:
        dip_pool = stage1_scored
    dip_cands = dip_pool.sort("_dip_pre", descending=True).head(shortlist_per_bucket)["symbol"].to_list()
    trend_cands = (
        stage1_scored.sort("_trend_pre", descending=True).head(shortlist_per_bucket)["symbol"].to_list()
    )
    sell_cands = (
        stage1_scored.sort("_sell_pre", descending=True)
        .head(max(6, shortlist_per_bucket - 2))["symbol"]
        .to_list()
    )

    shortlist = sorted(set(dip_cands + trend_cands + sell_cands + extras))
    etf_syms = {
        normalize_yahoo_symbol(e.symbol)
        for e in (*cfg.universe.index_etfs, *cfg.universe.sector_etfs)
    } | {normalize_yahoo_symbol(cfg.universe.cash_etf)}

    shortlist_df = stage1.filter(pl.col("symbol").is_in(shortlist))
    spot_map = {
        str(r["symbol"]): float(r["last_price"])
        for r in shortlist_df.select(["symbol", "last_price"]).iter_rows(named=True)
        if r["last_price"] is not None
    }

    # Stage 2: Deep concurrent live enrichment (intraday VWAP/RVOL + options + analyst estimates + Form 4)
    enrichments = live.fetch_enrichments(shortlist, etf_symbols=etf_syms, spot_prices=spot_map)
    insiders = _fetch_insiders_if_enabled(
        symbols=shortlist,
        etf_syms=etf_syms,
        universe=universe,
        cfg=cfg,
        include_insiders=include_insiders and provider is None,
    )
    pos_set = {normalize_yahoo_symbol(p) for p in cfg.universe.positions}
    enriched_df = _merge_enrichment(
        base_rows=list(shortlist_df.iter_rows(named=True)),
        enrichments=enrichments,
        sector_map=sector_map,
        insiders=insiders,
        positions=pos_set,
    )

    dip_ideas = (
        enriched_df.filter(pl.col("symbol").is_in(dip_cands + extras))
        .sort("dip_buy_score", descending=True)
        .head(top_n)
    )
    momentum_ideas = (
        enriched_df.filter(pl.col("symbol").is_in(trend_cands + extras))
        .sort("trend_buy_score", descending=True)
        .head(top_n)
    )
    sell_alerts = (
        enriched_df.filter(pl.col("symbol").is_in(sell_cands + extras))
        .sort("sell_alert_score", descending=True)
        .head(top_n)
    )

    return LiveScanResult(
        as_of_utc=as_of_utc,
        regime=regime,
        scanned_universe_count=stage1.height,
        enriched_count=enriched_df.height,
        dip_buy_ideas=dip_ideas,
        momentum_buy_ideas=momentum_ideas,
        sell_alerts=sell_alerts,
        enriched_snapshot=enriched_df,
    )


def analyze_tickers(
    tickers: list[str],
    cfg: PlatformConfig,
    features: pl.DataFrame | None = None,
    universe: pl.DataFrame | None = None,
    provider: LiveDataProvider | None = None,
    include_insiders: bool = True,
) -> TickerAnalysisResult:
    """Instant deep-dive tactical dossier on any user-specified ticker(s)."""
    clean_syms = list(dict.fromkeys(normalize_yahoo_symbol(t) for t in tickers if t.strip()))
    if not clean_syms:
        raise ValueError("Provide at least one ticker symbol to analyze.")

    live = provider or YFinanceLiveProvider(batch_size=cfg.ingest.batch_size)
    as_of_utc = datetime.now(UTC)
    regime = live.fetch_market_regime(cfg.universe)
    sector_map = (
        {str(r["symbol"]): r for r in regime.sector_heatmap.iter_rows(named=True)}
        if not regime.sector_heatmap.is_empty()
        else {}
    )

    anchor = _load_structural_anchor(features, universe)
    live_snap = live.fetch_recent_daily_snapshot(clean_syms, period="3mo")
    if live_snap.is_empty():
        raise RuntimeError(f"Could not fetch live market data for: {', '.join(clean_syms)}")

    joined = live_snap.join(anchor, on="symbol", how="left")
    etf_syms = {
        normalize_yahoo_symbol(e.symbol)
        for e in (*cfg.universe.index_etfs, *cfg.universe.sector_etfs)
    } | {normalize_yahoo_symbol(cfg.universe.cash_etf)}
    if "asset_class" in joined.columns:
        for r in joined.select(["symbol", "asset_class"]).iter_rows(named=True):
            if r["asset_class"] in ("index_etf", "sector_etf", "cash_etf"):
                etf_syms.add(str(r["symbol"]))

    spot_map = {
        str(r["symbol"]): float(r["last_price"])
        for r in joined.select(["symbol", "last_price"]).iter_rows(named=True)
        if r["last_price"] is not None
    }
    enrichments = live.fetch_enrichments(clean_syms, etf_symbols=etf_syms, spot_prices=spot_map)
    insiders = _fetch_insiders_if_enabled(
        symbols=clean_syms,
        etf_syms=etf_syms,
        universe=universe,
        cfg=cfg,
        include_insiders=include_insiders and provider is None,
    )
    pos_set = {normalize_yahoo_symbol(p) for p in cfg.universe.positions}
    dossiers = _merge_enrichment(
        base_rows=list(joined.iter_rows(named=True)),
        enrichments=enrichments,
        sector_map=sector_map,
        insiders=insiders,
        positions=pos_set,
    )
    return TickerAnalysisResult(as_of_utc=as_of_utc, regime=regime, dossiers=dossiers)


def scan_watchlist(
    cfg: PlatformConfig,
    features: pl.DataFrame | None = None,
    universe: pl.DataFrame | None = None,
    provider: LiveDataProvider | None = None,
    include_insiders: bool = True,
) -> WatchlistScanResult:
    """Run deep live tactical triage across your configured watchlist, split into Holdings vs Watching."""
    wl_syms = list(
        dict.fromkeys(
            normalize_yahoo_symbol(s) for s in (*cfg.universe.positions, *cfg.universe.watchlist) if s.strip()
        )
    )
    if not wl_syms:
        raise ValueError("No tickers configured under `universe.watchlist` or `universe.positions`.")

    res = analyze_tickers(
        tickers=wl_syms,
        cfg=cfg,
        features=features,
        universe=universe,
        provider=provider,
        include_insiders=include_insiders,
    )
    # Sort each bucket by best opportunity (max of dip_buy_score and trend_buy_score)
    ranked = res.dossiers.with_columns(
        pl.max_horizontal("dip_buy_score", "trend_buy_score").alias("best_buy_score")
    ).sort("best_buy_score", descending=True)

    holdings = ranked.filter(pl.col("is_holding"))
    watching = ranked.filter(~pl.col("is_holding"))
    return WatchlistScanResult(
        as_of_utc=res.as_of_utc,
        regime=res.regime,
        holdings=holdings,
        watching=watching,
        all_dossiers=ranked,
    )
