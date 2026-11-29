"""Markdown & Parquet/CSV report rendering for `pq live` and `pq analyze`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from quant_platform.config import PlatformConfig
from quant_platform.live.provider import MarketRegimeSnapshot
from quant_platform.live.scanner import LiveScanResult, TickerAnalysisResult, WatchlistScanResult
from quant_platform.storage import LakehouseStore


def _pct(val: float | None, signed: bool = True) -> str:
    if val is None:
        return "-"
    return f"{val * 100:+.1f}%" if signed else f"{val * 100:.1f}%"


def _num(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:{fmt}}{suffix}"


def _rev_str(up: int | None, dn: int | None, net: int | None) -> str:
    if net is None:
        return "-"
    return f"{net:+d} ({up or 0}↑/{dn or 0}↓)"


def _render_regime_section(regime: MarketRegimeSnapshot, cash_etf: str) -> list[str]:
    vix_desc = _num(regime.vix, ".1f")
    if regime.vix_term_ratio is not None:
        term_txt = (
            "BACKWARDATION (panic)"
            if regime.vix_term_ratio >= 1.0
            else "flat / near-inversion"
            if regime.vix_term_ratio >= 0.98
            else "contango"
        )
        vix_desc += f" (VIX/VIX3M: {regime.vix_term_ratio:.2f} — {term_txt})"

    lines = [
        f"## 1. Live Market Stress & Sector Regime — **`{regime.regime_label}`**",
        "",
        f"- **Indices (1D):** `SPY` {_pct(regime.spy_day_chg)} (5D {_pct(regime.spy_5d_chg)}) | "
        f"`QQQ` {_pct(regime.qqq_day_chg)} | `IWM` {_pct(regime.iwm_day_chg)} | "
        f"`{cash_etf}` ${_num(regime.sgov_price, '.2f')}",
        f"- **Volatility & Credit:** `VIX` {vix_desc} | "
        f"Credit (`HYG - IEF` 5D): {_pct(regime.hyg_ief_5d_chg)}",
        "",
    ]

    if not regime.sector_heatmap.is_empty():
        lines.append("| Sector ETF | Name | Last | 1D | 5D | 20D | RSI-14 | RVOL |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in regime.sector_heatmap.iter_rows(named=True):
            lines.append(
                f"| `{r['symbol']}` | {r['sector_etf']} | ${_num(r['last_price'], '.2f')} | "
                f"{_pct(r['day_chg_pct'])} | {_pct(r['ret_5d'])} | {_pct(r['ret_20d'])} | "
                f"{_num(r['rsi_14'], '.0f')} | {_num(r['rvol_20d'], '.1f', 'x')} |"
            )
        lines.append("")
    return lines


def _render_tactical_table(df: pl.DataFrame, score_col: str) -> list[str]:
    if df.is_empty():
        return ["_No candidates matched this playbook._", ""]
    lines = [
        "| Verdict | Ticker | Sector | Score | Price | 1D | 5D | vs VWAP | RSI | RVOL "
        "| IV/HV | P/C Vol | 30D EPS Rev | Fwd P/E | Qual z | Flags |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
        "| ---: | ---: | :---: | ---: | ---: | :--- |",
    ]
    for r in df.iter_rows(named=True):
        tag = " ★" if r.get("is_holding") else ""
        lines.append(
            f"| **{r['verdict']}** | `{r['symbol']}`{tag} | {r.get('gics_sector') or '-'} | "
            f"{_num(r.get(score_col), '+.2f')} | ${_num(r.get('last_price'), '.2f')} | "
            f"{_pct(r.get('day_chg_pct'))} | {_pct(r.get('ret_5d'))} | "
            f"{_pct(r.get('dist_vwap_pct'))} | {_num(r.get('rsi_14'), '.0f')} | "
            f"{_num(r.get('effective_rvol'), '.1f', 'x')} | "
            f"{_num(r.get('iv_hv_ratio'), '.2f', 'x')} | "
            f"{_num(r.get('pc_vol_ratio'), '.2f')} | "
            f"{_rev_str(r.get('eps_rev_up_30d'), r.get('eps_rev_down_30d'), r.get('eps_rev_net_30d'))} | "
            f"{_num(r.get('forward_pe'), '.1f')} | "
            f"{_num(r.get('quality_composite'), '+.2f')} | {r.get('flags') or '-'} |"
        )
    lines.append("")
    return lines


def render_live_scan_markdown(res: LiveScanResult, cash_etf: str = "SGOV") -> str:
    lines: list[str] = [
        f"# On-Demand Live Tactical Signal Report ({res.as_of_utc.strftime('%Y-%m-%d %H:%M UTC')})",
        "",
        f"- **Universe Scanned:** {res.scanned_universe_count} symbols (Stage 1) -> "
        f"**{res.enriched_count}** deeply enriched with live intraday VWAP/RVOL, options flow/IV, "
        "and analyst estimates (Stage 2).",
        "- **Note:** Live Yahoo quotes/options are ~15-min delayed. Review flags (especially upcoming earnings) "
        "before deploying cash manually.",
        "",
    ]
    lines.extend(_render_regime_section(res.regime, cash_etf))

    lines.append("## 2. Playbook A — Quality Dislocation / Crash Dip-Buy Ideas")
    lines.append(
        "_High SEC EDGAR quality + intact analyst estimates experiencing sharp short-term selloffs, "
        "volume spikes, or options panic._\n"
    )
    lines.extend(_render_tactical_table(res.dip_buy_ideas, "dip_buy_score"))

    lines.append("## 3. Playbook B — Trend + Estimate Revisions + Options Flow Leaders")
    lines.append(
        "_Strong sector & stock momentum backed by upward 30D EPS revisions, quality, and healthy flow._\n"
    )
    lines.extend(_render_tactical_table(res.momentum_buy_ideas, "trend_buy_score"))

    lines.append("## 4. Playbook C — Live Sell / Avoid Alerts")
    lines.append(
        "_Weak fundamental quality, downward estimate revisions, below 200d SMA, or heavy put/volume breakdown._\n"
    )
    lines.extend(_render_tactical_table(res.sell_alerts, "sell_alert_score"))

    return "\n".join(lines)


def render_ticker_analysis_markdown(res: TickerAnalysisResult, cash_etf: str = "SGOV") -> str:
    lines: list[str] = [
        f"# On-Demand Ticker Dossier ({res.as_of_utc.strftime('%Y-%m-%d %H:%M UTC')})",
        "",
    ]
    lines.extend(_render_regime_section(res.regime, cash_etf))
    lines.append("## 2. Individual Ticker Verdicts & Deep Diagnostics")
    lines.append("")
    lines.extend(_render_tactical_table(res.dossiers, "dip_buy_score"))

    for r in res.dossiers.iter_rows(named=True):
        sym = r["symbol"]
        name = r.get("security_name") or sym
        sector = r.get("gics_sector") or "Unknown"
        rev_txt = _rev_str(
            r.get("eps_rev_up_30d"),
            r.get("eps_rev_down_30d"),
            r.get("eps_rev_net_30d"),
        )
        lines.extend(
            [
                f"### `{sym}` — {name} ({sector}) → **{r['verdict']}**",
                f"- **Scores:** Dip-Buy `{_num(r.get('dip_buy_score'), '+.2f')}` | "
                f"Trend-Buy `{_num(r.get('trend_buy_score'), '+.2f')}` | "
                f"Sell-Alert `{_num(r.get('sell_alert_score'), '+.2f')}`",
                f"- **Price & Intraday:** Last `${_num(r.get('last_price'), '.2f')}` | "
                f"1D `{_pct(r.get('day_chg_pct'))}` | 5D `{_pct(r.get('ret_5d'))}` | "
                f"20D `{_pct(r.get('ret_20d'))}` | VWAP `${_num(r.get('intraday_vwap'), '.2f')}` "
                f"(`{_pct(r.get('dist_vwap_pct'))}`) | RSI-14 `{_num(r.get('rsi_14'), '.0f')}` | "
                f"RVOL `{_num(r.get('effective_rvol'), '.1f', 'x')}`",
                f"- **Options Flow ({r.get('opt_expiry') or 'n/a'}):** "
                f"ATM IV `{_pct(r.get('atm_iv'), signed=False)}` | "
                f"IV/HV63 `{_num(r.get('iv_hv_ratio'), '.2f', 'x')}` | "
                f"P/C Vol `{_num(r.get('pc_vol_ratio'), '.2f')}` | "
                f"P/C OI `{_num(r.get('pc_oi_ratio'), '.2f')}` | "
                f"OTM Put-Call Skew `{_pct(r.get('put_call_skew'))}` | "
                f"Unusual: {r.get('top_unusual_contract') or 'none'}",
                f"- **Estimates & Valuation:** "
                f"Fwd P/E `{_num(r.get('forward_pe'), '.1f')}` | "
                f"EV/EBITDA `{_num(r.get('ev_to_ebitda'), '.1f')}` | "
                f"30D EPS Rev `{rev_txt}` | "
                f"+1Y EPS Growth `{_pct(r.get('eps_growth_next_y'))}` | "
                f"Target `${_num(r.get('target_mean'), '.2f')}` (`{_pct(r.get('target_upside_pct'))}`) | "
                f"Next Earnings: `{r.get('next_earnings_date') or 'n/a'}`",
                f"- **Structural Quality (SEC EDGAR PIT) & Sector:** "
                f"OpProf `{_pct(r.get('op_profitability'), signed=False)}` | "
                f"FCF/A `{_pct(r.get('fcf_to_assets'))}` | "
                f"Qual z `{_num(r.get('quality_composite'), '+.2f')}` | "
                f"12-1M `{_pct(r.get('mom_12_1'))}` | vs 200d SMA `{_pct(r.get('dist_sma_200'))}` | "
                f"Sector ETF `{r.get('sector_etf') or '-'}` 5D `{_pct(r.get('sector_etf_ret_5d'))}`",
                f"- **Key Flags:** {r.get('flags') or '-'}",
                "",
            ]
        )

    return "\n".join(lines)


def _regime_to_dict(regime: MarketRegimeSnapshot) -> dict[str, Any]:
    return {
        "as_of_utc": regime.as_of_utc.isoformat(),
        "regime_label": regime.regime_label,
        "spy_price": regime.spy_price,
        "spy_day_chg": regime.spy_day_chg,
        "spy_5d_chg": regime.spy_5d_chg,
        "qqq_day_chg": regime.qqq_day_chg,
        "iwm_day_chg": regime.iwm_day_chg,
        "vix": regime.vix,
        "vix3m": regime.vix3m,
        "vix_term_ratio": regime.vix_term_ratio,
        "hyg_ief_5d_chg": regime.hyg_ief_5d_chg,
        "sgov_price": regime.sgov_price,
    }


def save_live_scan_artifacts(
    res: LiveScanResult,
    cfg: PlatformConfig,
    store: LakehouseStore,
) -> Path:
    run_dir = store.create_run_dir("live_scan")
    md = render_live_scan_markdown(res, cash_etf=cfg.universe.cash_etf)
    (run_dir / "live_report.md").write_text(md, encoding="utf-8")
    store.write_json(_regime_to_dict(res.regime), run_dir / "market_regime.json")
    if not res.enriched_snapshot.is_empty():
        res.enriched_snapshot.write_parquet(run_dir / "enriched_snapshot.parquet", compression="zstd")
    if not res.dip_buy_ideas.is_empty():
        res.dip_buy_ideas.write_csv(run_dir / "dip_buy_ideas.csv")
    if not res.momentum_buy_ideas.is_empty():
        res.momentum_buy_ideas.write_csv(run_dir / "momentum_buy_ideas.csv")
    if not res.sell_alerts.is_empty():
        res.sell_alerts.write_csv(run_dir / "sell_alerts.csv")
    return run_dir


def save_ticker_analysis_artifacts(
    res: TickerAnalysisResult,
    cfg: PlatformConfig,
    store: LakehouseStore,
) -> Path:
    run_dir = store.create_run_dir("analyze")
    md = render_ticker_analysis_markdown(res, cash_etf=cfg.universe.cash_etf)
    (run_dir / "analysis_report.md").write_text(md, encoding="utf-8")
    store.write_json(_regime_to_dict(res.regime), run_dir / "market_regime.json")
    if not res.dossiers.is_empty():
        res.dossiers.write_parquet(run_dir / "dossiers.parquet", compression="zstd")
        res.dossiers.write_csv(run_dir / "dossiers.csv")
    return run_dir


def render_watchlist_markdown(res: WatchlistScanResult, cash_etf: str = "SGOV") -> str:
    lines: list[str] = [
        f"# Personal Watchlist & Positions Tactical Report ({res.as_of_utc.strftime('%Y-%m-%d %H:%M UTC')})",
        "",
        f"- **Tracked:** {res.all_dossiers.height} tickers "
        f"({res.holdings.height} current positions marked ★, {res.watching.height} watching)",
        "- **Signals Included:** Live intraday VWAP/RVOL, options IV/HV/Put-Call skew & unusual flow, "
        "30D analyst EPS revisions & forward P/E, SEC EDGAR PIT quality, sector momentum, and 90D SEC Form 4 insiders.",
        "",
    ]
    lines.extend(_render_regime_section(res.regime, cash_etf))

    lines.append("## 2. Your Current Positions (★) — Hold / Add-on-Dip / Trim Check")
    lines.append("_Ranked by strongest buy/add conviction down to Sell/Avoid alerts._\n")
    lines.extend(_render_tactical_table(res.holdings, "best_buy_score"))

    lines.append("## 3. Watchlist Opportunities (Not Currently Held)")
    lines.append("_Ranked by strongest Dip-Buy or Trend+Revision conviction right now._\n")
    lines.extend(_render_tactical_table(res.watching, "best_buy_score"))

    return "\n".join(lines)


def save_watchlist_artifacts(
    res: WatchlistScanResult,
    cfg: PlatformConfig,
    store: LakehouseStore,
) -> Path:
    run_dir = store.create_run_dir("watchlist")
    md = render_watchlist_markdown(res, cash_etf=cfg.universe.cash_etf)
    (run_dir / "watchlist_report.md").write_text(md, encoding="utf-8")
    store.write_json(_regime_to_dict(res.regime), run_dir / "market_regime.json")
    if not res.all_dossiers.is_empty():
        res.all_dossiers.write_parquet(run_dir / "watchlist_dossiers.parquet", compression="zstd")
        res.all_dossiers.write_csv(run_dir / "watchlist_dossiers.csv")
    return run_dir
