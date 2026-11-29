"""Monthly walk-forward backtester with T+1 execution, costs, SGOV cash, Rank IC, and factor eval."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from quant_platform.config import PlatformConfig

DIAGNOSTIC_FACTORS: tuple[tuple[str, str], ...] = (
    ("composite_score", "Composite Score"),
    ("z_risk_adj_mom_12_1", "Risk-Adj Mom (12-1)"),
    ("z_mom_12_1", "Momentum (12-1)"),
    ("z_mom_6_1", "Momentum (6-1)"),
    ("z_rev_1m", "1M Reversal (-ret_1m)"),
    ("z_low_vol_126d", "Low Volatility (126d)"),
    ("z_op_profitability", "Operating Profitability (PIT)"),
    ("z_gross_profitability", "Gross Profitability (PIT)"),
    ("z_fcf_to_assets", "FCF / Assets (PIT)"),
    ("z_accruals_quality", "Accruals Quality (PIT)"),
    ("z_rev_growth_yoy", "Revenue YoY Growth (PIT)"),
    ("z_delta_op_profitability", "Delta OpProf YoY (PIT)"),
    ("quality_composite", "Quality Pillar (PIT Avg)"),
)


@dataclass(frozen=True)
class PortfolioMetrics:
    name: str
    start_date: date
    end_date: date
    total_return: float
    cagr: float
    annual_vol: float
    sharpe_vs_rf: float
    max_drawdown: float
    calmar: float
    annual_turnover: float
    avg_cash_weight: float


@dataclass(frozen=True)
class FactorICStats:
    months: int
    mean_ic: float
    std_ic: float
    ic_ir: float
    ic_tstat: float
    pct_positive: float


@dataclass(frozen=True)
class BacktestResult:
    start_date: date
    end_date: date
    rebalance_count: int
    metrics: dict[str, PortfolioMetrics]
    daily_returns: pl.DataFrame
    monthly_ic: pl.DataFrame
    ic_stats: FactorICStats
    quintile_summary: pl.DataFrame
    factor_diagnostics: pl.DataFrame
    provider_note: str


def _compute_metrics(
    name: str,
    dates: list[date],
    daily_rets: np.ndarray,
    rf_rets: np.ndarray,
    total_turnover: float,
    avg_cash_weight: float,
) -> PortfolioMetrics:
    n_days = len(daily_rets)
    if n_days == 0:
        raise ValueError(f"No daily returns to compute metrics for {name}.")

    equity = np.cumprod(1.0 + daily_rets)
    total_ret = float(equity[-1] - 1.0)
    years = max(n_days / 252.0, 1.0 / 252.0)
    cagr = float(equity[-1] ** (1.0 / years) - 1.0) if equity[-1] > 0 else -1.0
    ann_vol = float(np.std(daily_rets, ddof=1) * math.sqrt(252.0)) if n_days > 1 else 0.0

    excess = daily_rets - rf_rets
    excess_std = float(np.std(excess, ddof=1)) if n_days > 1 else 0.0
    sharpe = (
        float((np.mean(excess) / excess_std) * math.sqrt(252.0))
        if excess_std > 1e-12
        else 0.0
    )

    running_max = np.maximum.accumulate(equity)
    drawdowns = equity / running_max - 1.0
    max_dd = float(np.min(drawdowns))
    calmar = float(cagr / abs(max_dd)) if max_dd < -1e-9 else 0.0
    ann_turnover = float(total_turnover / years)

    return PortfolioMetrics(
        name=name,
        start_date=dates[0],
        end_date=dates[-1],
        total_return=total_ret,
        cagr=cagr,
        annual_vol=ann_vol,
        sharpe_vs_rf=sharpe,
        max_drawdown=max_dd,
        calmar=calmar,
        annual_turnover=ann_turnover,
        avg_cash_weight=avg_cash_weight,
    )


def _month_end_signal_dates(trading_dates: list[date], start_date: date) -> list[date]:
    """Return last trading date of each calendar month >= start_date."""
    filtered = [d for d in trading_dates if d >= start_date]
    if not filtered:
        return []
    month_ends: list[date] = []
    for i, d in enumerate(filtered):
        if i == len(filtered) - 1 or (d.year, d.month) != (
            filtered[i + 1].year,
            filtered[i + 1].month,
        ):
            month_ends.append(d)
    return month_ends


def _build_cash_daily_return_map(
    prices: pl.DataFrame,
    risk_free: pl.DataFrame | None,
    trading_dates: list[date],
    cash_etf: str,
) -> dict[date, float]:
    """Daily cash return: SGOV total return when available, else FRED DGS3MO daily return."""
    rf_map: dict[date, float] = {}
    if risk_free is not None and not risk_free.is_empty():
        for row in risk_free.select(["date", "rf_daily_return"]).iter_rows(named=True):
            if row["rf_daily_return"] is not None:
                rf_map[row["date"]] = float(row["rf_daily_return"])

    sgov_map: dict[date, float] = {}
    sgov_df = (
        prices.filter(pl.col("symbol") == cash_etf)
        .sort("date")
        .with_columns((pl.col("adj_close") / pl.col("adj_close").shift(1) - 1.0).alias("ret"))
        .filter(pl.col("ret").is_not_null())
    )
    for row in sgov_df.select(["date", "ret"]).iter_rows(named=True):
        sgov_map[row["date"]] = float(row["ret"])

    out: dict[date, float] = {}
    last_rf = 0.0
    for d in trading_dates:
        if d in rf_map:
            last_rf = rf_map[d]
        out[d] = sgov_map[d] if d in sgov_map else last_rf
    return out


def _trailing_rf_12m_from_map(
    cash_ret_map: dict[date, float],
    trading_dates: list[date],
    idx: int,
) -> float:
    start_idx = max(0, idx - 251)
    prod = 1.0
    for j in range(start_idx, idx + 1):
        prod *= 1.0 + cash_ret_map.get(trading_dates[j], 0.0)
    return prod - 1.0


def _select_hysteresis_buy_weights(
    day_eq: pl.DataFrame,
    prev_holdings: set[str],
    top_n: int,
    hold_rank: int,
    max_per_sector: int | None,
    require_uptrend: bool,
    park_unfilled_in_cash: bool,
) -> tuple[dict[str, float], float]:
    """Select target equity weights with hysteresis band, optional sector cap, and SGOV parking."""
    if day_eq.is_empty():
        return {}, 1.0

    eligible = day_eq
    if require_uptrend:
        eligible = eligible.filter(pl.col("trend_up").fill_null(False))
    if eligible.is_empty():
        return {}, 1.0

    ordered = eligible.sort("score_rank")
    selected: list[str] = []
    selected_set: set[str] = set()
    sector_counts: dict[str, int] = {}

    def _can_add(sec: str) -> bool:
        return max_per_sector is None or sector_counts.get(sec, 0) < max_per_sector

    # Pass 1: keep prior holdings still inside hysteresis hold_rank
    for row in ordered.select(["symbol", "score_rank", "gics_sector"]).iter_rows(named=True):
        if len(selected) >= top_n:
            break
        sym = str(row["symbol"])
        rank = int(row["score_rank"])
        sec = str(row["gics_sector"] or "Unknown")
        if sym in prev_holdings and rank <= hold_rank and _can_add(sec):
            selected.append(sym)
            selected_set.add(sym)
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

    # Pass 2: fill open slots with highest-ranked remaining candidates
    for row in ordered.select(["symbol", "gics_sector"]).iter_rows(named=True):
        if len(selected) >= top_n:
            break
        sym = str(row["symbol"])
        sec = str(row["gics_sector"] or "Unknown")
        if sym not in selected_set and _can_add(sec):
            selected.append(sym)
            selected_set.add(sym)
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

    if not selected:
        return {}, 1.0

    if park_unfilled_in_cash:
        slot_weight = 1.0 / float(top_n)
        weights = {sym: slot_weight for sym in selected}
        cash_weight = max(0.0, 1.0 - slot_weight * len(selected))
    else:
        slot_weight = 1.0 / float(len(selected))
        weights = {sym: slot_weight for sym in selected}
        cash_weight = 0.0

    return weights, cash_weight


def _one_way_turnover(old_weights: dict[str, float], new_weights: dict[str, float]) -> float:
    all_keys = set(old_weights) | set(new_weights)
    return 0.5 * sum(abs(new_weights.get(k, 0.0) - old_weights.get(k, 0.0)) for k in all_keys)


def _simulate_holding_period(
    target_weights: dict[str, float],
    cash_weight: float,
    period_dates: list[date],
    ret_lookup: dict[tuple[date, str], float],
    cash_ret_map: dict[date, float],
    one_way_turnover: float,
    cost_bps_per_side: float,
) -> tuple[list[float], dict[str, float]]:
    """Simulate daily drifting portfolio returns across (exec_date_k, exec_date_{k+1}]."""
    trade_cost = (cost_bps_per_side / 10_000.0) * (2.0 * one_way_turnover)

    cur_w = dict(target_weights)
    cur_cash = cash_weight
    daily_rets: list[float] = []

    for day_idx, d in enumerate(period_dates):
        gross_ret = 0.0
        next_w: dict[str, float] = {}
        for sym, w in cur_w.items():
            r = ret_lookup.get((d, sym), 0.0)
            gross_ret += w * r
            next_w[sym] = w * (1.0 + r)

        rf_r = cash_ret_map.get(d, 0.0)
        gross_ret += cur_cash * rf_r
        next_cash = cur_cash * (1.0 + rf_r)

        net_ret = gross_ret - (trade_cost if day_idx == 0 else 0.0)
        daily_rets.append(net_ret)

        total_val = sum(next_w.values()) + next_cash
        if total_val > 1e-12:
            cur_w = {sym: val / total_val for sym, val in next_w.items()}
            cur_cash = next_cash / total_val

    return daily_rets, cur_w


def _summarize_factor_diagnostics(
    factor_ics: dict[str, list[float]],
    factor_q1: dict[str, list[float]],
    factor_q5: dict[str, list[float]],
) -> pl.DataFrame:
    rows = []
    for col, label in DIAGNOSTIC_FACTORS:
        ics = factor_ics.get(col, [])
        if len(ics) < 2:
            continue
        ic_arr = np.array(ics, dtype=np.float64)
        mean_ic = float(np.mean(ic_arr))
        std_ic = float(np.std(ic_arr, ddof=1))
        ic_ir = (mean_ic / std_ic) if std_ic > 1e-12 else 0.0
        ic_tstat = (mean_ic / (std_ic / math.sqrt(len(ic_arr)))) if std_ic > 1e-12 else 0.0
        pct_pos = float(np.mean(ic_arr > 0.0))

        q1_arr = np.array(factor_q1[col], dtype=np.float64)
        q5_arr = np.array(factor_q5[col], dtype=np.float64)
        q1_ann = float(np.prod(1.0 + q1_arr) ** (12.0 / len(q1_arr)) - 1.0)
        q5_ann = float(np.prod(1.0 + q5_arr) ** (12.0 / len(q5_arr)) - 1.0)
        q1_vol = float(np.std(q1_arr, ddof=1) * math.sqrt(12.0)) if len(q1_arr) > 1 else 0.0
        q1_rv = (q1_ann / q1_vol) if q1_vol > 1e-12 else 0.0

        rows.append(
            {
                "factor": label,
                "column": col,
                "months": len(ic_arr),
                "mean_ic": mean_ic,
                "ic_ir": ic_ir,
                "ic_tstat": ic_tstat,
                "pct_positive": pct_pos,
                "q1_ann_return": q1_ann,
                "q5_ann_return": q5_ann,
                "q1_minus_q5": q1_ann - q5_ann,
                "q1_ret_to_vol": q1_rv,
            }
        )
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def run_backtest(
    features: pl.DataFrame,
    prices: pl.DataFrame,
    cfg: PlatformConfig,
    risk_free: pl.DataFrame | None = None,
) -> BacktestResult:
    """Run monthly walk-forward validation of Stock Buy/Sell ideas & ETF Dual-Momentum ideas."""
    bt = cfg.backtest
    bt_start = date.fromisoformat(bt.start_date)

    trading_dates = prices.select("date").unique().sort("date")["date"].to_list()
    if len(trading_dates) < 30:
        raise ValueError("Insufficient trading dates in daily_prices to run backtest.")

    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    signal_dates = _month_end_signal_dates(trading_dates, bt_start)

    schedule: list[tuple[date, date]] = []
    for sig_d in signal_dates:
        sig_idx = date_to_idx[sig_d]
        exec_idx = sig_idx + bt.execution_lag_days
        if exec_idx < len(trading_dates):
            schedule.append((sig_d, trading_dates[exec_idx]))

    if len(schedule) < 2:
        raise ValueError(
            f"Need at least 2 monthly rebalance periods on/after {bt.start_date} "
            f"(found {len(schedule)})."
        )

    daily_ret_df = (
        prices.sort(["symbol", "date"])
        .with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0).alias(
                "daily_ret"
            )
        )
        .filter(pl.col("daily_ret").is_not_null())
        .select(["date", "symbol", "daily_ret"])
    )
    ret_lookup: dict[tuple[date, str], float] = {
        (row[0], row[1]): float(row[2]) for row in daily_ret_df.iter_rows()
    }
    cash_ret_map = _build_cash_daily_return_map(
        prices=prices,
        risk_free=risk_free,
        trading_dates=trading_dates,
        cash_etf=cfg.universe.cash_etf,
    )

    sig_date_set = {s for s, _ in schedule[:-1]}
    elig_features = features.filter(
        pl.col("date").is_in(list(sig_date_set)) & pl.col("is_eligible")
    )
    by_sig_date: dict[date, pl.DataFrame] = {
        sig_d: elig_features.filter(pl.col("date") == sig_d) for sig_d in sig_date_set
    }

    strats = (
        "stock_buy_ideas",
        "stock_sell_ideas",
        "etf_buy_ideas",
        "ew_sp500",
        "spy",
        "cash_sgov",
    )
    daily_series: dict[str, list[float]] = {k: [] for k in strats}
    all_sim_dates: list[date] = []

    prev_w: dict[str, dict[str, float]] = {k: {} for k in strats}
    total_turnover: dict[str, float] = {k: 0.0 for k in strats}
    cash_weights_log: dict[str, list[float]] = {k: [] for k in strats}

    ic_rows: list[dict[str, object]] = []
    quintile_monthly_rets: dict[int, list[float]] = {q: [] for q in range(1, 6)}

    present_diag_cols = [col for col, _ in DIAGNOSTIC_FACTORS if col in features.columns]
    factor_ics: dict[str, list[float]] = {col: [] for col in present_diag_cols}
    factor_q1: dict[str, list[float]] = {col: [] for col in present_diag_cols}
    factor_q5: dict[str, list[float]] = {col: [] for col in present_diag_cols}

    for k in range(len(schedule) - 1):
        sig_d, exec_start = schedule[k]
        _, exec_end = schedule[k + 1]

        start_i = date_to_idx[exec_start]
        end_i = date_to_idx[exec_end]
        period_dates = trading_dates[start_i + 1 : end_i + 1]
        if not period_dates:
            continue

        day_feat = by_sig_date.get(sig_d, pl.DataFrame())
        day_eq = (
            day_feat.filter(pl.col("asset_class") == "equity")
            if not day_feat.is_empty()
            else pl.DataFrame()
        )
        day_etf = (
            day_feat.filter(pl.col("asset_class").is_in(["index_etf", "sector_etf"]))
            if not day_feat.is_empty()
            else pl.DataFrame()
        )

        # 1. Stock Buy Ideas (Top N + Hysteresis + Sector Cap + optional SGOV cash parking)
        buy_w, buy_cash = _select_hysteresis_buy_weights(
            day_eq=day_eq,
            prev_holdings=set(prev_w["stock_buy_ideas"]),
            top_n=bt.stock_top_n,
            hold_rank=bt.hysteresis_hold_rank,
            max_per_sector=bt.max_stocks_per_sector,
            require_uptrend=cfg.signals.require_uptrend_for_buy,
            park_unfilled_in_cash=bt.park_unfilled_in_cash,
        )

        # 2. Stock Sell Ideas Basket (Bottom N equal-weight)
        if not day_eq.is_empty():
            sell_syms = (
                day_eq.sort("score_rank", descending=True)
                .head(bt.stock_top_n)["symbol"]
                .to_list()
            )
            sell_w = {s: 1.0 / len(sell_syms) for s in sell_syms}
            sell_cash = 0.0
        else:
            sell_w, sell_cash = {}, 1.0

        # 3. ETF Buy Ideas (Dual Momentum: trend_up & mom_12_1 > trailing 12M cash hurdle)
        rf_12m = _trailing_rf_12m_from_map(cash_ret_map, trading_dates, date_to_idx[sig_d])
        if not day_etf.is_empty():
            etf_pass = day_etf.filter(pl.col("trend_up").fill_null(False))
            if cfg.signals.etf_require_excess_mom_over_rf:
                etf_pass = etf_pass.filter(pl.col("mom_12_1") > rf_12m)
            etf_chosen = (
                etf_pass.sort("composite_score", descending=True)
                .head(bt.etf_top_n)["symbol"]
                .to_list()
            )
            if etf_chosen:
                w_slot = 1.0 / float(bt.etf_top_n)
                etf_w = {s: w_slot for s in etf_chosen}
                etf_cash = max(0.0, 1.0 - w_slot * len(etf_chosen))
            else:
                etf_w, etf_cash = {}, 1.0
        else:
            etf_w, etf_cash = {}, 1.0

        # 4. Equal-Weight S&P 500 Universe Benchmark
        if not day_eq.is_empty():
            all_eq_syms = day_eq["symbol"].to_list()
            ew_w = {s: 1.0 / len(all_eq_syms) for s in all_eq_syms}
            ew_cash = 0.0
        else:
            ew_w, ew_cash = {}, 1.0

        # 5. SPY & Cash/SGOV Benchmarks
        spy_w, spy_cash = ({"SPY": 1.0}, 0.0)
        cash_w, cash_only = ({}, 1.0)

        targets = {
            "stock_buy_ideas": (buy_w, buy_cash, bt.cost_bps_per_side),
            "stock_sell_ideas": (sell_w, sell_cash, bt.cost_bps_per_side),
            "etf_buy_ideas": (etf_w, etf_cash, bt.cost_bps_per_side),
            "ew_sp500": (ew_w, ew_cash, 0.0),
            "spy": (spy_w, spy_cash, 0.0),
            "cash_sgov": (cash_w, cash_only, 0.0),
        }

        for name, (tw, cw, cost_bps) in targets.items():
            to = _one_way_turnover(prev_w[name], tw)
            total_turnover[name] += to
            cash_weights_log[name].append(cw)
            p_rets, end_w = _simulate_holding_period(
                target_weights=tw,
                cash_weight=cw,
                period_dates=period_dates,
                ret_lookup=ret_lookup,
                cash_ret_map=cash_ret_map,
                one_way_turnover=to,
                cost_bps_per_side=cost_bps,
            )
            daily_series[name].extend(p_rets)
            prev_w[name] = end_w

        all_sim_dates.extend(period_dates)

        # --- Monthly Cross-Sectional Rank IC, Quintiles & Per-Factor Diagnostics ---
        if day_eq.height >= 10:
            fwd_ret_by_sym: dict[str, float] = {}
            for sym in day_eq["symbol"].to_list():
                comp = 1.0
                for d in period_dates:
                    comp *= 1.0 + ret_lookup.get((d, str(sym)), 0.0)
                fwd_ret_by_sym[str(sym)] = comp - 1.0

            scores: list[float] = []
            fwd_rets: list[float] = []
            ranks: list[int] = []
            n_elig = day_eq.height
            for row in day_eq.select(["symbol", "composite_score", "score_rank"]).iter_rows():
                sym, sc, rk = str(row[0]), float(row[1]), int(row[2])
                scores.append(sc)
                fwd_rets.append(fwd_ret_by_sym[sym])
                ranks.append(rk)

            corr, _ = spearmanr(scores, fwd_rets)
            if not math.isnan(corr):
                ic_rows.append(
                    {
                        "signal_date": sig_d,
                        "exec_start": exec_start,
                        "exec_end": exec_end,
                        "n_stocks": n_elig,
                        "rank_ic": float(corr),
                    }
                )

            q_buckets: dict[int, list[float]] = {q: [] for q in range(1, 6)}
            for rk, fr in zip(ranks, fwd_rets, strict=True):
                q = min(5, int(((rk - 1) * 5) // n_elig) + 1)
                q_buckets[q].append(fr)
            for q in range(1, 6):
                if q_buckets[q]:
                    quintile_monthly_rets[q].append(float(np.mean(q_buckets[q])))

            # Per-factor Rank IC and Q1 vs Q5
            for col in present_diag_cols:
                sub = day_eq.select(["symbol", col]).filter(pl.col(col).is_not_null())
                if sub.height < 15:
                    continue
                pairs = [
                    (float(r[1]), fwd_ret_by_sym[str(r[0])])
                    for r in sub.iter_rows()
                    if str(r[0]) in fwd_ret_by_sym
                ]
                if len(pairs) < 15:
                    continue
                f_vals = [p[0] for p in pairs]
                f_rets = [p[1] for p in pairs]
                f_ic, _ = spearmanr(f_vals, f_rets)
                if math.isnan(f_ic):
                    continue
                pairs.sort(key=lambda x: x[0], reverse=True)
                q_size = max(1, len(pairs) // 5)
                factor_ics[col].append(float(f_ic))
                factor_q1[col].append(float(np.mean([p[1] for p in pairs[:q_size]])))
                factor_q5[col].append(float(np.mean([p[1] for p in pairs[-q_size:]])))

    if not all_sim_dates:
        raise ValueError("Backtest simulation produced 0 daily observations.")

    rf_arr = np.array(daily_series["cash_sgov"], dtype=np.float64)
    metrics: dict[str, PortfolioMetrics] = {}
    for name in strats:
        arr = np.array(daily_series[name], dtype=np.float64)
        avg_cw = float(np.mean(cash_weights_log[name])) if cash_weights_log[name] else 0.0
        metrics[name] = _compute_metrics(
            name=name,
            dates=all_sim_dates,
            daily_rets=arr,
            rf_rets=rf_arr,
            total_turnover=total_turnover[name],
            avg_cash_weight=avg_cw,
        )

    daily_returns_df = pl.DataFrame(
        {"date": all_sim_dates, **{name: daily_series[name] for name in strats}}
    )

    ic_df = (
        pl.DataFrame(ic_rows)
        if ic_rows
        else pl.DataFrame(
            schema={
                "signal_date": pl.Date,
                "exec_start": pl.Date,
                "exec_end": pl.Date,
                "n_stocks": pl.Int64,
                "rank_ic": pl.Float64,
            }
        )
    )
    if ic_rows:
        ic_vals = np.array([float(r["rank_ic"]) for r in ic_rows], dtype=np.float64)
        mean_ic = float(np.mean(ic_vals))
        std_ic = float(np.std(ic_vals, ddof=1)) if len(ic_vals) > 1 else 0.0
        ic_ir = (mean_ic / std_ic) if std_ic > 1e-12 else 0.0
        ic_tstat = (mean_ic / (std_ic / math.sqrt(len(ic_vals)))) if std_ic > 1e-12 else 0.0
        pct_pos = float(np.mean(ic_vals > 0.0))
        ic_stats = FactorICStats(
            months=len(ic_vals),
            mean_ic=mean_ic,
            std_ic=std_ic,
            ic_ir=ic_ir,
            ic_tstat=ic_tstat,
            pct_positive=pct_pos,
        )
    else:
        ic_stats = FactorICStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)

    q_rows = []
    for q in range(1, 6):
        m_rets = np.array(quintile_monthly_rets[q], dtype=np.float64)
        if len(m_rets) > 0:
            ann_ret = float(np.prod(1.0 + m_rets) ** (12.0 / len(m_rets)) - 1.0)
            ann_vol = float(np.std(m_rets, ddof=1) * math.sqrt(12.0)) if len(m_rets) > 1 else 0.0
            sharpe_raw = (ann_ret / ann_vol) if ann_vol > 1e-12 else 0.0
            q_label = "Top 20%" if q == 1 else "Bottom 20%" if q == 5 else f"{(q - 1) * 20}-{q * 20}%"
            q_rows.append(
                {
                    "quintile": f"Q{q} ({q_label})",
                    "months": len(m_rets),
                    "annualized_return": ann_ret,
                    "annualized_vol": ann_vol,
                    "return_to_vol": sharpe_raw,
                }
            )
    quintile_df = pl.DataFrame(q_rows) if q_rows else pl.DataFrame()
    factor_diag_df = _summarize_factor_diagnostics(factor_ics, factor_q1, factor_q5)

    providers = (
        prices.select("provider").unique()["provider"].to_list()
        if "provider" in prices.columns
        else ["unknown"]
    )
    if "yfinance" in providers:
        provider_note = (
            "Data source: yfinance (current S&P 500 constituents; delisted stocks absent). "
            "Compare Stock Buy Ideas against Equal-Weight S&P 500 Universe (`ew_sp500`) to "
            "measure ranking alpha net of universe survivorship bias."
        )
    else:
        provider_note = f"Data source(s): {', '.join(providers)}."

    return BacktestResult(
        start_date=all_sim_dates[0],
        end_date=all_sim_dates[-1],
        rebalance_count=len(schedule) - 1,
        metrics=metrics,
        daily_returns=daily_returns_df,
        monthly_ic=ic_df,
        ic_stats=ic_stats,
        quintile_summary=quintile_df,
        factor_diagnostics=factor_diag_df,
        provider_note=provider_note,
    )
