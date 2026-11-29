"""Generate actionable Buy / Sell ideas for individual S&P 500 stocks and Index/Sector ETFs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import polars as pl

from quant_platform.config import PlatformConfig


@dataclass(frozen=True)
class SignalReportData:
    as_of_date: date
    prior_date: date | None
    rf_12m_hurdle: float
    rf_source: str
    eligible_equity_count: int
    has_fundamentals: bool
    stock_buy_ideas: pl.DataFrame
    stock_sell_ideas: pl.DataFrame
    stock_buy_exits: pl.DataFrame
    index_etf_ideas: pl.DataFrame
    sector_etf_ideas: pl.DataFrame


def _resolve_as_of_date(features: pl.DataFrame, as_of: date | None) -> date:
    dates = features.select("date").unique().sort("date")["date"].to_list()
    if not dates:
        raise ValueError("Feature table is empty.")
    if as_of is None:
        return dates[-1]
    valid = [d for d in dates if d <= as_of]
    if not valid:
        raise ValueError(f"No feature rows found on or before {as_of.isoformat()}.")
    return valid[-1]


def _resolve_prior_month_date(features: pl.DataFrame, as_of: date) -> date | None:
    """Find the last trading date in the previous calendar month (or ~21 trading days prior)."""
    earlier = (
        features.filter(pl.col("date") < as_of)
        .select("date")
        .unique()
        .sort("date")["date"]
        .to_list()
    )
    if not earlier:
        return None
    prev_month_dates = [d for d in earlier if (d.year, d.month) < (as_of.year, as_of.month)]
    if prev_month_dates:
        return prev_month_dates[-1]
    return earlier[max(0, len(earlier) - 21)]


def _trailing_rf_12m(
    features: pl.DataFrame,
    risk_free: pl.DataFrame | None,
    as_of: date,
    cash_etf: str,
) -> tuple[float, str]:
    """Compute trailing 12M risk-free hurdle from SGOV (if available) or FRED DGS3MO."""
    sgov_row = features.filter(
        (pl.col("symbol") == cash_etf) & (pl.col("date") == as_of) & pl.col("ret_12m").is_not_null()
    )
    if not sgov_row.is_empty():
        val = float(sgov_row["ret_12m"][0])
        return val, f"{cash_etf}_12m_total_return"

    if risk_free is not None and not risk_free.is_empty():
        rf_hist = risk_free.filter(pl.col("date") <= as_of).sort("date").tail(252)
        if not rf_hist.is_empty():
            compounded = float((1.0 + rf_hist["rf_daily_return"]).product() - 1.0)
            return compounded, "fred_dgs3mo_12m"

    return 0.0, "zero_fallback"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:+.1f}%"


def _stock_reason(row: dict[str, object], action: str) -> str:
    parts: list[str] = []
    pct = row.get("score_pct")
    if pct is not None:
        if action == "BUY":
            parts.append(f"Top {max(1, round((1.0 - float(pct)) * 100))}% composite")
        else:
            parts.append(f"Bottom {max(1, round(float(pct) * 100))}% composite")
    parts.append(f"12-1M {_fmt_pct(row.get('mom_12_1'))}")
    op_prof = row.get("op_profitability")
    if op_prof is not None:
        parts.append(f"OpProf {float(op_prof) * 100:.1f}%")
    fcf_a = row.get("fcf_to_assets")
    if fcf_a is not None:
        parts.append(f"FCF/A {float(fcf_a) * 100:.1f}%")
    vol = row.get("vol_126d")
    if vol is not None:
        parts.append(f"vol {float(vol) * 100:.0f}%")
    dist = row.get("dist_sma_200")
    if dist is not None:
        direction = "above" if float(dist) >= 0 else "below"
        parts.append(f"{abs(float(dist)) * 100:.1f}% {direction} 200d SMA")
    sec_rank = row.get("sector_rank")
    sector = row.get("gics_sector")
    if sec_rank is not None and sector and action == "BUY":
        parts.append(f"#{int(sec_rank)} in {sector}")
    return "; ".join(parts)


def _select_stock_buys(day_eq: pl.DataFrame, cfg: PlatformConfig) -> pl.DataFrame:
    candidates = day_eq
    if cfg.signals.require_uptrend_for_buy:
        candidates = candidates.filter(pl.col("trend_up").fill_null(False))
    ordered = candidates.sort("score_rank")
    cap = cfg.signals.max_stocks_per_sector
    if cap is None:
        return ordered.head(cfg.signals.stock_buy_top_n)

    selected_syms: list[str] = []
    sector_counts: dict[str, int] = {}
    for row in ordered.select(["symbol", "gics_sector"]).iter_rows(named=True):
        if len(selected_syms) >= cfg.signals.stock_buy_top_n:
            break
        sec = str(row["gics_sector"] or "Unknown")
        if sector_counts.get(sec, 0) >= cap:
            continue
        selected_syms.append(str(row["symbol"]))
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    if not selected_syms:
        return ordered.head(0)
    return ordered.filter(pl.col("symbol").is_in(selected_syms)).sort("score_rank")


def _select_stock_sells(day_eq: pl.DataFrame, cfg: PlatformConfig) -> pl.DataFrame:
    candidates = day_eq
    if cfg.signals.require_downtrend_for_sell:
        candidates = candidates.filter(~pl.col("trend_up").fill_null(True))
    return candidates.sort("score_rank", descending=True).head(cfg.signals.stock_sell_bottom_n)


def _classify_etf_group(
    day_etf: pl.DataFrame,
    prior_map: dict[str, int],
    rf_12m: float,
    cfg: PlatformConfig,
    cash_etf: str,
) -> pl.DataFrame:
    if day_etf.is_empty():
        return day_etf

    ordered = day_etf.sort("score_rank")
    n = ordered.height
    buy_cutoff = max(1, int(round(n * cfg.signals.etf_buy_top_fraction)))
    rows: list[dict[str, object]] = []

    for row in ordered.iter_rows(named=True):
        sym = str(row["symbol"])
        rank = int(row["score_rank"])
        prior_rank = prior_map.get(sym)
        rank_delta = (prior_rank - rank) if prior_rank is not None else None
        mom = float(row["mom_12_1"])
        excess_mom = mom - rf_12m
        trend_up = bool(row["trend_up"]) if row["trend_up"] is not None else False
        dist_200 = float(row["dist_sma_200"]) if row["dist_sma_200"] is not None else 0.0
        vol = float(row["vol_126d"])

        beats_cash = excess_mom > 0.0 if cfg.signals.etf_require_excess_mom_over_rf else True

        if trend_up and beats_cash and rank <= buy_cutoff:
            action = "BUY"
            reason = (
                f"Rank #{rank}/{n}; above 200d SMA ({dist_200 * 100:+.1f}%); "
                f"12-1M {mom * 100:+.1f}% ({excess_mom * 100:+.1f}% vs {cash_etf})"
            )
        elif (not trend_up) and (excess_mom <= 0.0 or rank > n - buy_cutoff):
            action = "SELL"
            reason = (
                f"Rank #{rank}/{n}; below 200d SMA ({dist_200 * 100:+.1f}%); "
                f"12-1M {mom * 100:+.1f}% ({excess_mom * 100:+.1f}% vs {cash_etf})"
            )
        else:
            action = "NEUTRAL"
            trend_txt = "above" if trend_up else "below"
            reason = (
                f"Rank #{rank}/{n}; {trend_txt} 200d SMA ({dist_200 * 100:+.1f}%); "
                f"12-1M {mom * 100:+.1f}% ({excess_mom * 100:+.1f}% vs {cash_etf})"
            )

        rows.append(
            {
                "symbol": sym,
                "security_name": row["security_name"],
                "asset_class": row["asset_class"],
                "action": action,
                "score_rank": rank,
                "prior_rank": prior_rank,
                "rank_delta": rank_delta,
                "composite_score": float(row["composite_score"]),
                "mom_12_1": mom,
                "excess_mom_vs_cash": excess_mom,
                "vol_126d": vol,
                "dist_sma_200": dist_200,
                "close": float(row["close"]),
                "reason": reason,
            }
        )

    return pl.DataFrame(rows)


def _build_stock_idea_rows(
    df: pl.DataFrame,
    action: str,
    prior_syms: set[str],
    prior_rank_map: dict[str, int],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in df.iter_rows(named=True):
        sym = str(row["symbol"])
        rank = int(row["score_rank"])
        pr = prior_rank_map.get(sym)
        rows.append(
            {
                "symbol": sym,
                "security_name": row["security_name"],
                "gics_sector": row["gics_sector"],
                "action": action,
                "status": "CONTINUING" if sym in prior_syms else "NEW",
                "score_rank": rank,
                "prior_rank": pr,
                "rank_delta": (pr - rank) if pr is not None else None,
                "sector_rank": int(row["sector_rank"]) if row["sector_rank"] is not None else None,
                "composite_score": float(row["composite_score"]),
                "mom_12_1": float(row["mom_12_1"]),
                "vol_126d": float(row["vol_126d"]),
                "dist_sma_200": float(row["dist_sma_200"])
                if row["dist_sma_200"] is not None
                else None,
                "op_profitability": float(row["op_profitability"])
                if row.get("op_profitability") is not None
                else None,
                "fcf_to_assets": float(row["fcf_to_assets"])
                if row.get("fcf_to_assets") is not None
                else None,
                "quality_composite": float(row["quality_composite"])
                if row.get("quality_composite") is not None
                else None,
                "filed_date": row.get("filed_date"),
                "close": float(row["close"]),
                "reason": _stock_reason(row, action),
            }
        )
    return rows


def generate_signals(
    features: pl.DataFrame,
    cfg: PlatformConfig,
    risk_free: pl.DataFrame | None = None,
    as_of: date | None = None,
) -> SignalReportData:
    """Generate Buy / Sell ideas for S&P 500 individual stocks and Index/Sector ETFs."""
    as_of_date = _resolve_as_of_date(features, as_of)
    prior_date = _resolve_prior_month_date(features, as_of_date)
    rf_12m, rf_source = _trailing_rf_12m(features, risk_free, as_of_date, cfg.universe.cash_etf)

    day_df = features.filter((pl.col("date") == as_of_date) & pl.col("is_eligible"))
    prior_df = (
        features.filter((pl.col("date") == prior_date) & pl.col("is_eligible"))
        if prior_date is not None
        else pl.DataFrame(schema=features.schema)
    )

    prior_rank_map = {
        str(r["symbol"]): int(r["score_rank"])
        for r in prior_df.select(["symbol", "score_rank"]).iter_rows(named=True)
        if r["score_rank"] is not None
    }

    # --- Individual S&P 500 stocks ---
    day_eq = day_df.filter(pl.col("asset_class") == "equity")
    prior_eq = prior_df.filter(pl.col("asset_class") == "equity")
    has_fundamentals = (
        "op_profitability" in day_eq.columns
        and day_eq.filter(pl.col("op_profitability").is_not_null()).height > 0
    )

    prior_buy_syms = (
        set(_select_stock_buys(prior_eq, cfg)["symbol"].to_list())
        if not prior_eq.is_empty()
        else set()
    )
    prior_sell_syms = (
        set(_select_stock_sells(prior_eq, cfg)["symbol"].to_list())
        if not prior_eq.is_empty()
        else set()
    )

    raw_buys = _select_stock_buys(day_eq, cfg)
    raw_sells = _select_stock_sells(day_eq, cfg)

    buy_rows = _build_stock_idea_rows(raw_buys, "BUY", prior_buy_syms, prior_rank_map)
    sell_rows = _build_stock_idea_rows(raw_sells, "SELL", prior_sell_syms, prior_rank_map)

    # Stocks that were BUY last month but exited BUY this month
    current_buy_syms = {str(r["symbol"]) for r in buy_rows}
    exited_syms = sorted(prior_buy_syms - current_buy_syms)
    exit_rows = []
    day_eq_map = {str(r["symbol"]): r for r in day_eq.iter_rows(named=True)}
    for sym in exited_syms:
        cur = day_eq_map.get(sym)
        pr = prior_rank_map.get(sym)
        if cur is not None:
            cur_rank = int(cur["score_rank"])
            trend_up = bool(cur["trend_up"]) if cur["trend_up"] is not None else False
            rank_txt = (
                f"Fell from #{pr} to #{cur_rank}"
                if (pr is not None and cur_rank > pr)
                else f"Rank #{pr} -> #{cur_rank}"
            )
            why = rank_txt if trend_up else f"{rank_txt}; broke below 200d SMA"
            exit_rows.append(
                {
                    "symbol": sym,
                    "security_name": cur["security_name"],
                    "gics_sector": cur["gics_sector"],
                    "prior_rank": pr,
                    "current_rank": cur_rank,
                    "mom_12_1": float(cur["mom_12_1"]),
                    "dist_sma_200": float(cur["dist_sma_200"])
                    if cur["dist_sma_200"] is not None
                    else None,
                    "reason": why,
                }
            )
        else:
            exit_rows.append(
                {
                    "symbol": sym,
                    "security_name": sym,
                    "gics_sector": "",
                    "prior_rank": pr,
                    "current_rank": None,
                    "mom_12_1": None,
                    "dist_sma_200": None,
                    "reason": "No longer eligible (price/liquidity/data)",
                }
            )

    stock_buy_df = pl.DataFrame(buy_rows) if buy_rows else pl.DataFrame()
    stock_sell_df = pl.DataFrame(sell_rows) if sell_rows else pl.DataFrame()
    stock_exits_df = pl.DataFrame(exit_rows) if exit_rows else pl.DataFrame()

    # --- Index & Sector ETFs ---
    index_etf_df = _classify_etf_group(
        day_etf=day_df.filter(pl.col("asset_class") == "index_etf"),
        prior_map=prior_rank_map,
        rf_12m=rf_12m,
        cfg=cfg,
        cash_etf=cfg.universe.cash_etf,
    )
    sector_etf_df = _classify_etf_group(
        day_etf=day_df.filter(pl.col("asset_class") == "sector_etf"),
        prior_map=prior_rank_map,
        rf_12m=rf_12m,
        cfg=cfg,
        cash_etf=cfg.universe.cash_etf,
    )

    return SignalReportData(
        as_of_date=as_of_date,
        prior_date=prior_date,
        rf_12m_hurdle=rf_12m,
        rf_source=rf_source,
        eligible_equity_count=day_eq.height,
        has_fundamentals=has_fundamentals,
        stock_buy_ideas=stock_buy_df,
        stock_sell_ideas=stock_sell_df,
        stock_buy_exits=stock_exits_df,
        index_etf_ideas=index_etf_df,
        sector_etf_ideas=sector_etf_df,
    )
