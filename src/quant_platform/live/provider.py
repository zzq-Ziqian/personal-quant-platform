"""Live data provider protocol and free yfinance implementation (intraday, options, estimates)."""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import yfinance as yf

from quant_platform.config import UniverseConfig
from quant_platform.ingest.universe import normalize_yahoo_symbol

# Suppress noisy yfinance 404 warnings for ETFs/tickers without optional endpoints
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

SECTOR_TO_ETF: dict[str, str] = {
    "Information Technology": "XLK",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Utilities": "XLU",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
}


@dataclass(frozen=True)
class MarketRegimeSnapshot:
    as_of_utc: datetime
    regime_label: str
    spy_price: float | None
    spy_day_chg: float | None
    spy_5d_chg: float | None
    qqq_day_chg: float | None
    iwm_day_chg: float | None
    vix: float | None
    vix3m: float | None
    vix_term_ratio: float | None
    hyg_ief_5d_chg: float | None
    sgov_price: float | None
    sector_heatmap: pl.DataFrame


@dataclass(frozen=True)
class TickerEnrichment:
    symbol: str
    # Intraday 15m microstructure
    intraday_last: float | None = None
    intraday_vwap: float | None = None
    dist_vwap_pct: float | None = None
    intraday_range_pos: float | None = None
    intraday_rvol: float | None = None
    # Options flow & implied volatility
    opt_expiry: str | None = None
    atm_iv: float | None = None
    pc_vol_ratio: float | None = None
    pc_oi_ratio: float | None = None
    put_call_skew: float | None = None
    total_opt_volume: int | None = None
    unusual_vol_oi: float | None = None
    top_unusual_contract: str | None = None
    # Analyst estimates, revisions & valuation
    forward_pe: float | None = None
    trailing_pe: float | None = None
    ev_to_ebitda: float | None = None
    short_pct_float: float | None = None
    eps_rev_up_30d: int | None = None
    eps_rev_down_30d: int | None = None
    eps_rev_net_30d: int | None = None
    eps_growth_next_y: float | None = None
    target_mean: float | None = None
    target_upside_pct: float | None = None
    next_earnings_date: date | None = None
    days_to_earnings: int | None = None
    # SEC Form 4 open-market insider activity (90d)
    insider_buyers_90d: int | None = None
    insider_buy_usd_90d: float | None = None
    insider_sellers_90d: int | None = None
    insider_sell_usd_90d: float | None = None
    insider_signal: str | None = None


class LiveDataProvider(Protocol):
    """Protocol for on-demand live quotes, intraday bars, options flow, and estimates."""

    name: str

    def fetch_recent_daily_snapshot(
        self,
        symbols: list[str],
        period: str = "3mo",
    ) -> pl.DataFrame: ...

    def fetch_market_regime(self, universe_cfg: UniverseConfig) -> MarketRegimeSnapshot: ...

    def fetch_enrichments(
        self,
        symbols: list[str],
        etf_symbols: set[str],
        spot_prices: dict[str, float],
    ) -> dict[str, TickerEnrichment]: ...


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    return int(round(f)) if f is not None else None


def _compute_rsi_14(closes: np.ndarray) -> float | None:
    if len(closes) < 15:
        return None
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains[-14:]))
    avg_loss = float(np.mean(losses[-14:]))
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def _extract_symbol_df(raw: pd.DataFrame, symbol: str, multi: bool) -> pd.DataFrame | None:
    if raw is None or raw.empty:
        return None
    if multi:
        if not isinstance(raw.columns, pd.MultiIndex):
            return None
        if symbol not in raw.columns.get_level_values(0):
            return None
        sub = raw[symbol].copy()
    else:
        sub = raw.copy()
        if isinstance(sub.columns, pd.MultiIndex):
            if symbol in sub.columns.get_level_values(0):
                sub = sub[symbol].copy()
            else:
                sub.columns = [c[0] for c in sub.columns]
    sub = sub.dropna(how="all")
    return None if sub.empty else sub


def _classify_regime(
    vix: float | None,
    vix_ratio: float | None,
    spy_day: float | None,
    spy_5d: float | None,
    hyg_ief_5d: float | None,
) -> str:
    if (
        (vix is not None and vix >= 28.0)
        or (vix_ratio is not None and vix_ratio >= 1.05)
        or (spy_day is not None and spy_day <= -0.025)
        or (spy_5d is not None and spy_5d <= -0.05)
    ):
        return "PANIC / CRASH"
    if (
        (vix is not None and vix >= 21.0)
        or (vix_ratio is not None and vix_ratio >= 0.98)
        or (spy_day is not None and spy_day <= -0.012)
        or (hyg_ief_5d is not None and hyg_ief_5d <= -0.015)
    ):
        return "ELEVATED STRESS"
    if spy_5d is not None and spy_5d <= -0.02:
        return "PULLBACK / CAUTION"
    return "NORMAL / RISK-ON"


def _select_target_expirations(expirations: tuple[str, ...], today: date) -> list[str]:
    """Select up to 2 near-term liquid expirations (prefer 5..45 DTE to avoid 0DTE noise)."""
    if not expirations:
        return []
    parsed: list[tuple[int, str]] = []
    for exp in expirations:
        try:
            d = date.fromisoformat(exp)
            dte = (d - today).days
            if dte >= 1:
                parsed.append((dte, exp))
        except ValueError:
            continue
    if not parsed:
        return list(expirations[:1])

    preferred = [exp for dte, exp in parsed if 5 <= dte <= 45]
    if len(preferred) >= 2:
        return preferred[:2]
    if len(preferred) == 1:
        others = [exp for _, exp in parsed if exp != preferred[0]]
        return preferred + others[:1]
    return [exp for _, exp in parsed[:2]]


def _analyze_options_chain(
    ticker: yf.Ticker,
    spot: float | None,
) -> dict[str, Any]:
    """Extract ATM IV, Put/Call volume & OI ratios, OTM skew, and unusual Vol/OI strike."""
    empty = {
        "opt_expiry": None,
        "atm_iv": None,
        "pc_vol_ratio": None,
        "pc_oi_ratio": None,
        "put_call_skew": None,
        "total_opt_volume": None,
        "unusual_vol_oi": None,
        "top_unusual_contract": None,
    }
    try:
        exps = ticker.options
    except Exception:
        return empty
    if not exps:
        return empty

    chosen = _select_target_expirations(tuple(exps), date.today())
    if not chosen:
        return empty

    total_call_vol = 0.0
    total_put_vol = 0.0
    total_call_oi = 0.0
    total_put_oi = 0.0
    atm_iv: float | None = None
    skew: float | None = None
    best_unusual_ratio = 0.0
    best_unusual_desc: str | None = None

    for idx, exp in enumerate(chosen):
        try:
            chain = ticker.option_chain(exp)
        except Exception:
            continue
        calls = chain.calls if chain.calls is not None else pd.DataFrame()
        puts = chain.puts if chain.puts is not None else pd.DataFrame()

        if not calls.empty:
            total_call_vol += float(pd.to_numeric(calls["volume"], errors="coerce").fillna(0).sum())
            total_call_oi += float(pd.to_numeric(calls["openInterest"], errors="coerce").fillna(0).sum())
        if not puts.empty:
            total_put_vol += float(pd.to_numeric(puts["volume"], errors="coerce").fillna(0).sum())
            total_put_oi += float(pd.to_numeric(puts["openInterest"], errors="coerce").fillna(0).sum())

        # Compute ATM IV & ~7% OTM Put-Call skew on primary target expiry
        if idx == 0 and spot is not None and spot > 0 and not calls.empty and not puts.empty:
            c_clean = calls.copy()
            p_clean = puts.copy()
            c_clean["iv"] = pd.to_numeric(c_clean["impliedVolatility"], errors="coerce")
            p_clean["iv"] = pd.to_numeric(p_clean["impliedVolatility"], errors="coerce")
            c_clean = c_clean[(c_clean["iv"] > 0.02) & (c_clean["iv"] < 5.0)]
            p_clean = p_clean[(p_clean["iv"] > 0.02) & (p_clean["iv"] < 5.0)]

            if not c_clean.empty and not p_clean.empty:
                c_atm = c_clean.iloc[(c_clean["strike"] - spot).abs().argsort()[:1]]
                p_atm = p_clean.iloc[(p_clean["strike"] - spot).abs().argsort()[:1]]
                atm_iv = float(0.5 * (c_atm["iv"].iloc[0] + p_atm["iv"].iloc[0]))

                # OTM Put (~93% of spot) vs OTM Call (~107% of spot)
                otm_put = p_clean.iloc[(p_clean["strike"] - spot * 0.93).abs().argsort()[:1]]
                otm_call = c_clean.iloc[(c_clean["strike"] - spot * 1.07).abs().argsort()[:1]]
                skew = float(otm_put["iv"].iloc[0] - otm_call["iv"].iloc[0])

        # Unusual options flow: highest Volume / OpenInterest spike among liquid strikes near spot
        for side, df_side in (("CALL", calls), ("PUT", puts)):
            if df_side.empty:
                continue
            vols = pd.to_numeric(df_side["volume"], errors="coerce").fillna(0.0)
            ois = pd.to_numeric(df_side["openInterest"], errors="coerce").fillna(0.0)
            strikes = pd.to_numeric(df_side["strike"], errors="coerce")
            for v, oi, k in zip(vols, ois, strikes, strict=True):
                if v < 200 or not math.isfinite(k):
                    continue
                if spot is not None and spot > 0 and not (0.75 * spot <= k <= 1.25 * spot):
                    continue
                ratio = float(v / max(oi, 10.0))
                if ratio > best_unusual_ratio:
                    best_unusual_ratio = ratio
                    best_unusual_desc = f"{exp} {side} ${k:g} (vol {int(v):,}, {ratio:.1f}x OI)"

    pc_vol = (total_put_vol / total_call_vol) if total_call_vol > 0 else None
    pc_oi = (total_put_oi / total_call_oi) if total_call_oi > 0 else None
    tot_vol = int(round(total_call_vol + total_put_vol))

    return {
        "opt_expiry": chosen[0],
        "atm_iv": atm_iv,
        "pc_vol_ratio": pc_vol,
        "pc_oi_ratio": pc_oi,
        "put_call_skew": skew,
        "total_opt_volume": tot_vol if tot_vol > 0 else None,
        "unusual_vol_oi": best_unusual_ratio if best_unusual_ratio >= 1.5 else None,
        "top_unusual_contract": best_unusual_desc if best_unusual_ratio >= 1.5 else None,
    }


def _analyze_intraday_15m(ticker: yf.Ticker) -> dict[str, Any]:
    """Compute latest session VWAP, VWAP deviation, intraday range position, and intraday RVOL."""
    empty = {
        "intraday_last": None,
        "intraday_vwap": None,
        "dist_vwap_pct": None,
        "intraday_range_pos": None,
        "intraday_rvol": None,
    }
    try:
        hist = ticker.history(period="5d", interval="15m")
    except Exception:
        return empty
    if hist is None or hist.empty:
        return empty

    hist = hist.dropna(subset=["Close"]).copy()
    if hist.empty:
        return empty

    idx_dates = pd.to_datetime(hist.index).date
    hist["_session"] = idx_dates
    sessions = sorted(set(idx_dates))
    latest_session = sessions[-1]
    today_bars = hist[hist["_session"] == latest_session]
    if today_bars.empty:
        return empty

    last_px = float(today_bars["Close"].iloc[-1])
    high_px = float(today_bars["High"].max())
    low_px = float(today_bars["Low"].min())
    range_pos = (
        float((last_px - low_px) / (high_px - low_px)) if (high_px - low_px) > 1e-9 else 0.5
    )

    typical = (today_bars["High"] + today_bars["Low"] + today_bars["Close"]) / 3.0
    vols = pd.to_numeric(today_bars["Volume"], errors="coerce").fillna(0.0)
    tot_vol = float(vols.sum())
    vwap = float((typical * vols).sum() / tot_vol) if tot_vol > 0 else last_px
    dist_vwap = (last_px / vwap - 1.0) if vwap > 0 else None

    # Intraday time-of-day normalized RVOL vs prior sessions using same bar count
    n_bars_today = len(today_bars)
    prior_vols: list[float] = []
    for prev_s in sessions[:-1]:
        prev_bars = hist[hist["_session"] == prev_s].head(n_bars_today)
        pv = float(pd.to_numeric(prev_bars["Volume"], errors="coerce").fillna(0.0).sum())
        if pv > 0:
            prior_vols.append(pv)
    intra_rvol = (
        float(tot_vol / np.mean(prior_vols)) if (prior_vols and tot_vol > 0) else None
    )

    return {
        "intraday_last": last_px,
        "intraday_vwap": vwap,
        "dist_vwap_pct": dist_vwap,
        "intraday_range_pos": range_pos,
        "intraday_rvol": intra_rvol,
    }


def _analyze_estimates_and_valuation(
    ticker: yf.Ticker,
    spot: float | None,
) -> dict[str, Any]:
    """Fetch live analyst EPS revisions, consensus growth, target upside, valuation, and earnings date."""
    out: dict[str, Any] = {
        "forward_pe": None,
        "trailing_pe": None,
        "ev_to_ebitda": None,
        "short_pct_float": None,
        "eps_rev_up_30d": None,
        "eps_rev_down_30d": None,
        "eps_rev_net_30d": None,
        "eps_growth_next_y": None,
        "target_mean": None,
        "target_upside_pct": None,
        "next_earnings_date": None,
        "days_to_earnings": None,
    }

    try:
        info = ticker.info or {}
        out["forward_pe"] = _safe_float(info.get("forwardPE"))
        out["trailing_pe"] = _safe_float(info.get("trailingPE"))
        out["ev_to_ebitda"] = _safe_float(info.get("enterpriseToEbitda"))
        out["short_pct_float"] = _safe_float(info.get("shortPercentOfFloat"))
    except Exception:
        pass

    try:
        rev = ticker.eps_revisions
        if rev is not None and not rev.empty:
            col_map = {str(c).lower(): c for c in rev.columns}
            up_col = col_map.get("uplast30days")
            dn_col = col_map.get("downlast30days")
            up_sum = int(pd.to_numeric(rev[up_col], errors="coerce").fillna(0).sum()) if up_col else 0
            dn_sum = int(pd.to_numeric(rev[dn_col], errors="coerce").fillna(0).sum()) if dn_col else 0
            out["eps_rev_up_30d"] = up_sum
            out["eps_rev_down_30d"] = dn_sum
            out["eps_rev_net_30d"] = up_sum - dn_sum
    except Exception:
        pass

    try:
        est = ticker.earnings_estimate
        if est is not None and not est.empty and "growth" in est.columns:
            if "+1y" in est.index:
                out["eps_growth_next_y"] = _safe_float(est.loc["+1y", "growth"])
            elif "0y" in est.index:
                out["eps_growth_next_y"] = _safe_float(est.loc["0y", "growth"])
    except Exception:
        pass

    try:
        targets = ticker.analyst_price_targets or {}
        t_mean = _safe_float(targets.get("mean"))
        out["target_mean"] = t_mean
        if t_mean is not None and spot is not None and spot > 0:
            out["target_upside_pct"] = t_mean / spot - 1.0
    except Exception:
        pass

    try:
        cal = ticker.calendar or {}
        earn_dates = cal.get("Earnings Date")
        today = datetime.now(ZoneInfo("America/New_York")).date()
        if isinstance(earn_dates, list) and earn_dates:
            days = [d.date() if isinstance(d, datetime) else d for d in earn_dates if isinstance(d, date)]
            future = [day for day in days if day >= today]
            chosen_d = min(future, default=None)
            if chosen_d is not None:
                out["next_earnings_date"] = chosen_d
                delta_d = (chosen_d - today).days
                out["days_to_earnings"] = delta_d if delta_d >= 0 else None
    except Exception:
        pass

    return out


class YFinanceLiveProvider:
    """Free on-demand live data provider built on yfinance."""

    name = "yfinance_live"

    def __init__(self, batch_size: int = 50, max_workers: int = 6) -> None:
        self.batch_size = batch_size
        self.max_workers = max_workers

    def fetch_recent_daily_snapshot(
        self,
        symbols: list[str],
        period: str = "3mo",
    ) -> pl.DataFrame:
        """Batch-download recent daily bars (including current live bar) and compute tactical stats."""
        unique_syms = sorted({normalize_yahoo_symbol(s) for s in symbols})
        if not unique_syms:
            return pl.DataFrame()

        chunks = [
            unique_syms[i : i + self.batch_size]
            for i in range(0, len(unique_syms), self.batch_size)
        ]
        rows: list[dict[str, Any]] = []

        for batch in chunks:
            raw = yf.download(
                tickers=batch if len(batch) > 1 else batch[0],
                period=period,
                interval="1d",
                auto_adjust=True,
                actions=False,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            multi = len(batch) > 1
            for sym in batch:
                sub = _extract_symbol_df(raw, sym, multi)
                if sub is None or "Close" not in sub.columns:
                    continue
                closes = pd.to_numeric(sub["Close"], errors="coerce").dropna().to_numpy(dtype=np.float64)
                vols = (
                    pd.to_numeric(sub["Volume"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                    if "Volume" in sub.columns
                    else np.zeros(len(closes))
                )
                if len(closes) < 2:
                    continue
                last_date = pd.to_datetime(sub.index[-1]).date()
                last_px = float(closes[-1])
                day_chg = float(closes[-1] / closes[-2] - 1.0)
                ret_5d = float(closes[-1] / closes[-6] - 1.0) if len(closes) >= 6 else None
                ret_20d = float(closes[-1] / closes[-21] - 1.0) if len(closes) >= 21 else None
                rsi_14 = _compute_rsi_14(closes)

                avg_vol_20 = float(np.mean(vols[-21:-1])) if len(vols) >= 21 else float(np.mean(vols[:-1]))
                rvol_20d = float(vols[-1] / avg_vol_20) if avg_vol_20 > 0 else None
                sma_20 = float(np.mean(closes[-20:])) if len(closes) >= 20 else None
                dist_sma_20 = (last_px / sma_20 - 1.0) if sma_20 and sma_20 > 0 else None
                high_60d = float(np.max(closes))
                dd_60d = (last_px / high_60d - 1.0) if high_60d > 0 else None

                rows.append(
                    {
                        "symbol": sym,
                        "live_date": last_date,
                        "last_price": last_px,
                        "day_chg_pct": day_chg,
                        "ret_5d": ret_5d,
                        "ret_20d": ret_20d,
                        "rsi_14": rsi_14,
                        "rvol_20d": rvol_20d,
                        "dist_sma_20": dist_sma_20,
                        "drawdown_60d": dd_60d,
                        "last_volume": int(round(vols[-1])) if len(vols) > 0 else 0,
                    }
                )

        return pl.DataFrame(rows) if rows else pl.DataFrame()

    def fetch_market_regime(self, universe_cfg: UniverseConfig) -> MarketRegimeSnapshot:
        """Fetch live market stress gauges (SPY/QQQ/IWM, ^VIX/^VIX3M, HYG/IEF, Sector ETFs)."""
        sector_syms = [normalize_yahoo_symbol(e.symbol) for e in universe_cfg.sector_etfs]
        sector_names = {normalize_yahoo_symbol(e.symbol): e.name for e in universe_cfg.sector_etfs}
        macro_syms = ["SPY", "QQQ", "IWM", "^VIX", "^VIX3M", "HYG", "IEF", universe_cfg.cash_etf]
        all_syms = sorted(set(macro_syms + sector_syms))

        snap = self.fetch_recent_daily_snapshot(all_syms, period="3mo")
        by_sym = {str(r["symbol"]): r for r in snap.iter_rows(named=True)} if not snap.is_empty() else {}

        def _get(sym: str, field: str) -> float | None:
            row = by_sym.get(sym)
            return _safe_float(row.get(field)) if row else None

        vix = _get("^VIX", "last_price")
        vix3m = _get("^VIX3M", "last_price")
        vix_ratio = (vix / vix3m) if (vix is not None and vix3m is not None and vix3m > 0) else None

        hyg_5d = _get("HYG", "ret_5d")
        ief_5d = _get("IEF", "ret_5d")
        hyg_ief_5d = (hyg_5d - ief_5d) if (hyg_5d is not None and ief_5d is not None) else None

        spy_day = _get("SPY", "day_chg_pct")
        spy_5d = _get("SPY", "ret_5d")
        regime_label = _classify_regime(vix, vix_ratio, spy_day, spy_5d, hyg_ief_5d)

        sec_rows = []
        for s in sector_syms:
            r = by_sym.get(s)
            if r is None:
                continue
            sec_rows.append(
                {
                    "symbol": s,
                    "sector_etf": sector_names.get(s, s),
                    "last_price": r["last_price"],
                    "day_chg_pct": r["day_chg_pct"],
                    "ret_5d": r["ret_5d"],
                    "ret_20d": r["ret_20d"],
                    "rsi_14": r["rsi_14"],
                    "rvol_20d": r["rvol_20d"],
                }
            )
        heatmap = (
            pl.DataFrame(sec_rows).sort("ret_5d", descending=True, nulls_last=True)
            if sec_rows
            else pl.DataFrame()
        )

        return MarketRegimeSnapshot(
            as_of_utc=datetime.now(UTC),
            regime_label=regime_label,
            spy_price=_get("SPY", "last_price"),
            spy_day_chg=spy_day,
            spy_5d_chg=spy_5d,
            qqq_day_chg=_get("QQQ", "day_chg_pct"),
            iwm_day_chg=_get("IWM", "day_chg_pct"),
            vix=vix,
            vix3m=vix3m,
            vix_term_ratio=vix_ratio,
            hyg_ief_5d_chg=hyg_ief_5d,
            sgov_price=_get(universe_cfg.cash_etf, "last_price"),
            sector_heatmap=heatmap,
        )

    def _enrich_one(self, symbol: str, is_etf: bool, spot: float | None) -> TickerEnrichment:
        t = yf.Ticker(symbol)
        intra = _analyze_intraday_15m(t)
        effective_spot = intra["intraday_last"] or spot
        opts = _analyze_options_chain(t, effective_spot)
        est = {} if is_etf else _analyze_estimates_and_valuation(t, effective_spot)
        return TickerEnrichment(
            symbol=symbol,
            **intra,
            **opts,
            **est,
        )

    def fetch_enrichments(
        self,
        symbols: list[str],
        etf_symbols: set[str],
        spot_prices: dict[str, float],
    ) -> dict[str, TickerEnrichment]:
        """Concurrently fetch live intraday, options, and estimates for shortlisted symbols."""
        unique_syms = sorted({normalize_yahoo_symbol(s) for s in symbols})
        if not unique_syms:
            return {}

        results: dict[str, TickerEnrichment] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(
                    self._enrich_one,
                    sym,
                    sym in etf_symbols,
                    spot_prices.get(sym),
                ): sym
                for sym in unique_syms
            }
            for fut in as_completed(futures):
                sym = futures[fut]
                try:
                    results[sym] = fut.result()
                except Exception:
                    results[sym] = TickerEnrichment(symbol=sym)
        return results
