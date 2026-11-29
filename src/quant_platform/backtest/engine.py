"""Monthly walk-forward backtester with explicit fills, corporate/unresolved exits, and attribution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any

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
class PortfolioAttribution:
    capm_alpha_annual: float
    beta_vs_spy: float
    r_squared_vs_spy: float
    active_return_vs_members: float
    info_ratio_vs_members: float
    active_return_vs_eligible: float
    info_ratio_vs_eligible: float
    active_return_vs_spy: float
    info_ratio_vs_spy: float
    max_single_sector_avg_weight: float


@dataclass(frozen=True)
class ExecutionAndCoverageAudit:
    membership_mode: str
    pit_coverage_start: str | None
    pit_coverage_end: str | None
    avg_seed_members: float | None
    avg_members_with_prices: float
    avg_eligible_equities: float
    avg_member_price_coverage_pct: float | None
    min_member_price_coverage_pct: float | None
    unfilled_entries_count: int
    halt_events_count: int
    resolved_exits_count: int
    unresolved_exits_count: int
    buy_cagr_if_unresolved_minus_30pct: float
    buy_cagr_if_unresolved_minus_100pct: float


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
    attribution: PortfolioAttribution
    sector_attribution: pl.DataFrame
    audit: ExecutionAndCoverageAudit
    unresolved_exits: pl.DataFrame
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


def _compute_attribution(
    buy_rets: np.ndarray,
    spy_rets: np.ndarray,
    members_rets: np.ndarray,
    eligible_rets: np.ndarray,
    rf_rets: np.ndarray,
    max_sector_avg_w: float,
) -> PortfolioAttribution:
    """Compute CAPM alpha/beta vs SPY and active return / IR vs matched benchmarks."""
    ex_buy = buy_rets - rf_rets
    ex_spy = spy_rets - rf_rets
    var_spy = float(np.var(ex_spy, ddof=1)) if len(ex_spy) > 1 else 0.0
    var_buy = float(np.var(ex_buy, ddof=1)) if len(ex_buy) > 1 else 0.0
    if var_spy > 1e-12:
        cov = float(np.cov(ex_buy, ex_spy, ddof=1)[0, 1])
        beta = cov / var_spy
        alpha_daily = float(np.mean(ex_buy) - beta * np.mean(ex_spy))
        alpha_ann = alpha_daily * 252.0
        r2 = (cov * cov) / (var_buy * var_spy) if var_buy > 1e-12 else 0.0
    else:
        beta, alpha_ann, r2 = 0.0, 0.0, 0.0

    def _active_ir(bench: np.ndarray) -> tuple[float, float]:
        diff = buy_rets - bench
        ann_diff = float(np.mean(diff) * 252.0)
        te = float(np.std(diff, ddof=1) * math.sqrt(252.0)) if len(diff) > 1 else 0.0
        ir = (ann_diff / te) if te > 1e-12 else 0.0
        return ann_diff, ir

    ar_mem, ir_mem = _active_ir(members_rets)
    ar_elig, ir_elig = _active_ir(eligible_rets)
    ar_spy, ir_spy = _active_ir(spy_rets)

    return PortfolioAttribution(
        capm_alpha_annual=alpha_ann,
        beta_vs_spy=beta,
        r_squared_vs_spy=r2,
        active_return_vs_members=ar_mem,
        info_ratio_vs_members=ir_mem,
        active_return_vs_eligible=ar_elig,
        info_ratio_vs_eligible=ir_elig,
        active_return_vs_spy=ar_spy,
        info_ratio_vs_spy=ir_spy,
        max_single_sector_avg_weight=max_sector_avg_w,
    )


def _month_end_signal_dates(
    trading_dates: list[date],
    start_date: date,
    end_date: date | None = None,
) -> list[date]:
    """Return last trading date of each calendar month in [start_date, end_date]."""
    return [
        d
        for i, d in enumerate(trading_dates[:-1])
        if d >= start_date
        and (end_date is None or d <= end_date)
        and (d.year, d.month) != (trading_dates[i + 1].year, trading_dates[i + 1].month)
    ]


def _tradable_bars(prices: pl.DataFrame) -> pl.DataFrame:
    valid = pl.col("adj_close").is_finite() & (pl.col("adj_close") > 0)
    if "volume" in prices.columns:
        valid &= pl.col("volume") > 0
    return prices.filter(valid)



def _monthly_execution_schedule(
    trading_dates: list[date],
    start_date: date,
    end_date: date | None,
    lag: int,
) -> list[tuple[date, date]]:
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    schedule = []
    for signal in _month_end_signal_dates(trading_dates, start_date, end_date):
        i = date_to_idx[signal] + lag
        if i < len(trading_dates) and (end_date is None or trading_dates[i] <= end_date):
            schedule.append((signal, trading_dates[i]))
    return schedule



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
    tradable_at_exec: set[str],
) -> tuple[dict[str, float], float, int]:
    """Select target equity weights requiring tradable entry fills on exec_start."""
    if day_eq.is_empty():
        return {}, 1.0, 0

    eligible = day_eq.filter(pl.col("score_rank").is_not_null())
    if require_uptrend:
        eligible = eligible.filter(pl.col("trend_up").fill_null(False))
    if eligible.is_empty():
        return {}, 1.0, 0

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

    # Missing entry fills leave an empty slot. Existing unavailable holdings are locked separately.
    tradable_selected = [symbol for symbol in selected if symbol in tradable_at_exec]
    unfilled_count = sum(
        symbol not in tradable_at_exec and symbol not in prev_holdings for symbol in selected
    )

    if not tradable_selected:
        return {}, 1.0, unfilled_count

    if park_unfilled_in_cash:
        slot_weight = 1.0 / float(top_n)
        weights = {sym: slot_weight for sym in tradable_selected}
        cash_weight = max(0.0, 1.0 - slot_weight * len(tradable_selected))
    else:
        slot_weight = 1.0 / float(len(tradable_selected))
        weights = {sym: slot_weight for sym in tradable_selected}
        cash_weight = 0.0

    return weights, cash_weight, unfilled_count


def _one_way_turnover(old_weights: dict[str, float], new_weights: dict[str, float]) -> float:
    all_keys = set(old_weights) | set(new_weights)
    return 0.5 * sum(abs(new_weights.get(k, 0.0) - old_weights.get(k, 0.0)) for k in all_keys)


def _lock_untradeable_weights(
    previous: dict[str, float],
    targets: dict[str, float],
    cash: float,
    tradable: set[str],
) -> tuple[dict[str, float], float]:
    """Carry unavailable positions at their pre-trade weights and size orders with remaining equity."""
    locked = {symbol: weight for symbol, weight in previous.items() if symbol not in tradable}
    if not locked:
        return targets, cash
    available = max(0.0, 1.0 - sum(locked.values()))
    executable = {symbol: weight for symbol, weight in targets.items() if symbol in tradable}
    target_total = sum(executable.values()) + cash
    if not target_total:
        return locked, available
    scale = available / target_total
    return locked | {symbol: weight * scale for symbol, weight in executable.items()}, cash * scale


def _apply_terminal_return(
    d: date, last_bar: date | None, event: tuple[date, float] | None, unresolved_return: float
) -> tuple[float, bool] | None:
    """Return the settlement return and whether realized proceeds are known."""
    if event is not None and (last_bar is None or event[0] >= last_bar):
        return (event[1], True) if d >= event[0] else None
    if last_bar is None or d > last_bar:
        return unresolved_return, False
    return None


def _simulate_holding_period(
    target_weights: dict[str, float],
    cash_weight: float,
    exec_start: date,
    period_dates: list[date],
    ret_lookup: dict[tuple[date, str], float],
    last_bar_date_by_sym: dict[str, date],
    corporate_exits_map: dict[str, tuple[date, float, str]],
    cash_ret_map: dict[date, float],
    one_way_turnover: float,
    cost_bps_per_side: float,
    unresolved_exit_return: float,
    track_events: bool = False,
    sec_id_by_sym: dict[str, str] | None = None,
) -> tuple[list[float], dict[str, float], list[dict[str, Any]], int, int]:
    """Simulate daily portfolio returns with explicit halts, corporate exits, and unresolved exits."""
    trade_cost = (cost_bps_per_side / 10_000.0) * (2.0 * one_way_turnover)

    cur_w = dict(target_weights)
    cur_cash = cash_weight
    daily_rets: list[float] = []
    unresolved_records: list[dict[str, Any]] = []
    halt_count = 0
    resolved_count = 0
    period_end = period_dates[-1]

    for day_idx, d in enumerate(period_dates):
        gross_ret = 0.0
        next_w: dict[str, float] = {}
        exit_cash_inflow = 0.0

        for sym, w in cur_w.items():
            mark = ret_lookup.get((d, sym))
            last_bar = last_bar_date_by_sym.get(sym)
            event = corporate_exits_map.get(sym)
            terminal = _apply_terminal_return(d, last_bar, event[:2] if event else None, unresolved_exit_return)
            marked_weight = w * (1.0 + (mark or 0.0))
            gross_ret += marked_weight - w
            if terminal is None:
                next_w[sym] = marked_weight
                if mark is None and track_events:
                    halt_count += 1
                continue

            exit_ret, resolved = terminal
            gross_ret += marked_weight * exit_ret
            exit_cash_inflow += marked_weight * (1.0 + exit_ret)
            if track_events and resolved:
                resolved_count += 1
            elif track_events:
                unresolved_records.append(
                    {
                        "symbol": sym,
                        "security_id": (sec_id_by_sym or {}).get(sym, sym),
                        "entry_date": exec_start,
                        "last_bar_date": last_bar,
                        "exit_detected_date": d,
                        "rebalance_end": period_end,
                        "weight_at_exit": round(float(w), 6),
                    }
                )

        rf_r = cash_ret_map.get(d, 0.0)
        gross_ret += cur_cash * rf_r
        next_cash = cur_cash * (1.0 + rf_r) + exit_cash_inflow

        net_ret = gross_ret - (trade_cost if day_idx == 0 else 0.0)
        daily_rets.append(net_ret)

        total_val = sum(next_w.values()) + next_cash
        if total_val > 1e-12:
            cur_w = {sym: val / total_val for sym, val in next_w.items()}
            cur_cash = next_cash / total_val

    return daily_rets, cur_w, unresolved_records, halt_count, resolved_count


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
    pit_membership: pl.DataFrame | None = None,
    corporate_exits: pl.DataFrame | None = None,
) -> BacktestResult:
    """Run monthly walk-forward validation with explicit fills, exits, coverage, and attribution."""
    bt = cfg.backtest
    bt_start = date.fromisoformat(bt.start_date)
    bt_end = date.fromisoformat(bt.end_date) if bt.end_date else None

    # Keep PIT evaluation within the seed coverage, including explicit date overrides.
    mem_mode = (
        str(features["membership_mode"][0])
        if ("membership_mode" in features.columns and not features.is_empty())
        else cfg.features.membership_mode
    )
    pit_cs = pit_ce = None
    if pit_membership is not None and not pit_membership.is_empty():
        pit_cs = pit_membership["coverage_start"].min()
        pit_ce = pit_membership["coverage_end"].max()
    if mem_mode == "pit":
        if pit_cs is None or pit_ce is None:
            raise ValueError("PIT backtests require historical membership coverage.")
        bt_start = max(bt_start, pit_cs)
        bt_end = min(bt_end, pit_ce) if bt_end is not None else pit_ce

    trading_dates = prices.select("date").unique().sort("date")["date"].to_list()
    if len(trading_dates) < 30:
        raise ValueError("Insufficient trading dates in daily_prices to run backtest.")

    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    schedule = _monthly_execution_schedule(trading_dates, bt_start, bt_end, bt.execution_lag_days)

    if len(schedule) < 2:
        raise ValueError(
            f"Need at least 2 monthly rebalance periods in [{bt_start}, {bt_end}] "
            f"(found {len(schedule)})."
        )

    # Share execution and mark eligibility across the simulator and ML labels.
    tradable_prices = _tradable_bars(prices)
    daily_ret_df = (
        tradable_prices.sort(["symbol", "date"])
        .with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0).alias(
                "daily_ret"
            )
        )
        .filter(pl.col("daily_ret").is_not_null())
        .select(["date", "symbol", "daily_ret"])
    )
    ret_lookup: dict[tuple[date, str], float] = {
        (row[0], str(row[1])): float(row[2]) for row in daily_ret_df.iter_rows()
    }
    last_bar_date_by_sym: dict[str, date] = {
        str(r["symbol"]): r["max_d"]
        for r in tradable_prices.group_by("symbol").agg(pl.col("date").max().alias("max_d")).iter_rows(named=True)
    }
    exec_date_set = {e for _, e in schedule}
    tradable_by_exec: dict[date, set[str]] = {
        r["date"]: set(r["syms"])
        for r in tradable_prices.filter(pl.col("date").is_in(list(exec_date_set)))
        .group_by("date")
        .agg(pl.col("symbol").unique().alias("syms"))
        .iter_rows(named=True)
    }

    # Optional known corporate exits map: symbol -> (exit_date, exit_return, exit_type)
    corporate_exits_map: dict[str, tuple[date, float, str]] = {}
    if corporate_exits is not None and not corporate_exits.is_empty():
        for r in corporate_exits.iter_rows(named=True):
            corporate_exits_map[str(r["symbol"])] = (
                r["exit_date"],
                float(r["exit_return"]),
                str(r.get("exit_type", "corporate_exit")),
            )

    for exec_date, tradable in tradable_by_exec.items():
        tradable.difference_update(
            symbol
            for symbol, event in corporate_exits_map.items()
            if event[0] <= exec_date and last_bar_date_by_sym.get(symbol, event[0]) <= event[0]
        )

    sec_id_by_sym: dict[str, str] = {}
    sector_by_sym: dict[str, str] = {}
    meta_cols = [c for c in ("symbol", "security_id", "gics_sector") if c in features.columns]
    for r in features.select(meta_cols).unique(subset=["symbol"], keep="last").iter_rows(named=True):
        s = str(r["symbol"])
        if "security_id" in r and r["security_id"] is not None:
            sec_id_by_sym[s] = str(r["security_id"])
        if "gics_sector" in r and r["gics_sector"] is not None:
            sector_by_sym[s] = str(r["gics_sector"])

    cash_ret_map = _build_cash_daily_return_map(
        prices=prices,
        risk_free=risk_free,
        trading_dates=trading_dates,
        cash_etf=cfg.universe.cash_etf,
    )

    sig_date_set = {s for s, _ in schedule[:-1]}
    sig_features_all = features.filter(pl.col("date").is_in(list(sig_date_set)))
    by_sig_date_all: dict[date, pl.DataFrame] = {
        sig_d: sig_features_all.filter(pl.col("date") == sig_d) for sig_d in sig_date_set
    }

    has_member_col = "is_sp500_member" in features.columns
    strats = (
        "stock_buy_ideas",
        "stock_sell_ideas",
        "etf_buy_ideas",
        "ew_sp500_members",
        "ew_eligible",
        "spy",
        "cash_sgov",
    )
    daily_series: dict[str, list[float]] = {k: [] for k in strats}
    all_sim_dates: list[date] = []

    prev_w: dict[str, dict[str, float]] = {k: {} for k in strats}
    total_turnover: dict[str, float] = {k: 0.0 for k in strats}
    cash_weights_log: dict[str, list[float]] = {k: [] for k in strats}
    sector_weight_history: list[dict[str, float]] = []

    ic_rows: list[dict[str, object]] = []
    quintile_monthly_rets: dict[int, list[float]] = {q: [] for q in range(1, 6)}

    present_diag_cols = [col for col, _ in DIAGNOSTIC_FACTORS if col in features.columns]
    factor_ics: dict[str, list[float]] = {col: [] for col in present_diag_cols}
    factor_q1: dict[str, list[float]] = {col: [] for col in present_diag_cols}
    factor_q5: dict[str, list[float]] = {col: [] for col in present_diag_cols}

    # Execution & coverage audit accumulators
    seed_member_counts: list[int] = []
    members_with_px_counts: list[int] = []
    eligible_counts: list[int] = []
    coverage_pcts: list[float] = []
    unfilled_entries_total = 0
    halt_events_total = 0
    resolved_exits_total = 0
    all_unresolved_exits: list[dict[str, Any]] = []

    for k in range(len(schedule) - 1):
        sig_d, exec_start = schedule[k]
        _, exec_end = schedule[k + 1]

        start_i = date_to_idx[exec_start]
        end_i = date_to_idx[exec_end]
        period_dates = trading_dates[start_i + 1 : end_i + 1]
        if not period_dates:
            continue

        tradable_exec = tradable_by_exec.get(exec_start, set())
        day_all = by_sig_date_all.get(sig_d, pl.DataFrame())

        if not day_all.is_empty():
            if has_member_col:
                day_members = day_all.filter(
                    (pl.col("asset_class") == "equity") & pl.col("is_sp500_member").fill_null(False)
                )
            else:
                day_members = day_all.filter(pl.col("asset_class") == "equity")
            day_eq = day_members.filter(
                pl.col("is_eligible") & pl.col("composite_score").is_not_null()
            )
            day_etf = day_all.filter(
                pl.col("asset_class").is_in(["index_etf", "sector_etf"])
                & pl.col("is_eligible")
                & pl.col("composite_score").is_not_null()
            )
        else:
            day_members = day_eq = day_etf = pl.DataFrame()

        # Track monthly coverage against PIT membership seed if available
        members_with_px_counts.append(day_members.height)
        eligible_counts.append(day_eq.height)
        if pit_membership is not None and not pit_membership.is_empty() and mem_mode == "pit":
            seed_active = pit_membership.filter(
                (pl.col("effective_start") <= sig_d) & (pl.col("effective_end") >= sig_d)
            ).height
            if seed_active > 0:
                seed_member_counts.append(seed_active)
                coverage_pcts.append(100.0 * day_members.height / seed_active)

        # 1. Stock Buy Ideas (Top N + Hysteresis + Sector Cap + tradable entry check)
        buy_w, buy_cash, n_unfilled = _select_hysteresis_buy_weights(
            day_eq=day_eq,
            prev_holdings=set(prev_w["stock_buy_ideas"]),
            top_n=bt.stock_top_n,
            hold_rank=bt.hysteresis_hold_rank,
            max_per_sector=bt.max_stocks_per_sector,
            require_uptrend=cfg.signals.require_uptrend_for_buy,
            park_unfilled_in_cash=bt.park_unfilled_in_cash,
            tradable_at_exec=tradable_exec,
        )
        unfilled_entries_total += n_unfilled

        # 2. Stock Sell Ideas Basket (Bottom N tradable on exec_start)
        if not day_eq.is_empty():
            sell_syms = [
                str(s)
                for s in day_eq.sort("score_rank", descending=True)["symbol"].to_list()
                if str(s) in tradable_exec
            ][: bt.stock_top_n]
            sell_w = {s: 1.0 / len(sell_syms) for s in sell_syms} if sell_syms else {}
            sell_cash = 0.0 if sell_syms else 1.0
        else:
            sell_w, sell_cash = {}, 1.0

        # 3. ETF Buy Ideas (Dual Momentum vs SGOV)
        rf_12m = _trailing_rf_12m_from_map(cash_ret_map, trading_dates, date_to_idx[sig_d])
        if not day_etf.is_empty():
            etf_pass = day_etf.filter(pl.col("trend_up").fill_null(False))
            if cfg.signals.etf_require_excess_mom_over_rf:
                etf_pass = etf_pass.filter(pl.col("mom_12_1") > rf_12m)
            etf_chosen = [
                str(s)
                for s in etf_pass.sort("composite_score", descending=True)["symbol"].to_list()
                if str(s) in tradable_exec
            ][: bt.etf_top_n]
            if etf_chosen:
                w_slot = 1.0 / float(bt.etf_top_n)
                etf_w = {s: w_slot for s in etf_chosen}
                etf_cash = max(0.0, 1.0 - w_slot * len(etf_chosen))
            else:
                etf_w, etf_cash = {}, 1.0
        else:
            etf_w, etf_cash = {}, 1.0

        # 4a. Distinct Benchmark 1: Equal-Weight S&P 500 Members (excludes custom watchlist!)
        if not day_members.is_empty():
            mem_syms = [
                str(s) for s in day_members["symbol"].to_list() if str(s) in tradable_exec
            ]
            ew_mem_w = {s: 1.0 / len(mem_syms) for s in mem_syms} if mem_syms else {}
            ew_mem_cash = 0.0 if mem_syms else 1.0
        else:
            ew_mem_w, ew_mem_cash = {}, 1.0

        # 4b. Distinct Benchmark 2: Equal-Weight Historically Eligible Basket
        if not day_eq.is_empty():
            elig_syms = [str(s) for s in day_eq["symbol"].to_list() if str(s) in tradable_exec]
            ew_elig_w = {s: 1.0 / len(elig_syms) for s in elig_syms} if elig_syms else {}
            ew_elig_cash = 0.0 if elig_syms else 1.0
        else:
            ew_elig_w, ew_elig_cash = {}, 1.0

        # 5. SPY & Cash/SGOV Benchmarks
        spy_w, spy_cash = ({"SPY": 1.0}, 0.0) if "SPY" in tradable_exec else ({}, 1.0)
        cash_w, cash_only = ({}, 1.0)

        targets = {
            "stock_buy_ideas": (buy_w, buy_cash, bt.cost_bps_per_side, True),
            "stock_sell_ideas": (sell_w, sell_cash, bt.cost_bps_per_side, False),
            "etf_buy_ideas": (etf_w, etf_cash, bt.cost_bps_per_side, False),
            "ew_sp500_members": (ew_mem_w, ew_mem_cash, 0.0, False),
            "ew_eligible": (ew_elig_w, ew_elig_cash, 0.0, False),
            "spy": (spy_w, spy_cash, 0.0, False),
            "cash_sgov": (cash_w, cash_only, 0.0, False),
        }

        for name, (tw, cw, cost_bps, track_ev) in targets.items():
            tw, cw = _lock_untradeable_weights(prev_w[name], tw, cw, tradable_exec)
            if name == "stock_buy_ideas":
                sec_w: dict[str, float] = {}
                for sym, weight in tw.items():
                    sector = sector_by_sym.get(sym, "Unknown")
                    sec_w[sector] = sec_w.get(sector, 0.0) + weight
                if cw > 0:
                    sec_w["Cash / SGOV"] = cw
                sector_weight_history.append(sec_w)
            to = _one_way_turnover(prev_w[name], tw)
            total_turnover[name] += to
            cash_weights_log[name].append(cw)
            p_rets, end_w, unres, n_halts, n_res = _simulate_holding_period(
                target_weights=tw,
                cash_weight=cw,
                exec_start=exec_start,
                period_dates=period_dates,
                ret_lookup=ret_lookup,
                last_bar_date_by_sym=last_bar_date_by_sym,
                corporate_exits_map=corporate_exits_map,
                cash_ret_map=cash_ret_map,
                one_way_turnover=to,
                cost_bps_per_side=cost_bps,
                unresolved_exit_return=bt.unresolved_exit_return,
                track_events=track_ev,
                sec_id_by_sym=sec_id_by_sym,
            )
            daily_series[name].extend(p_rets)
            prev_w[name] = end_w
            if track_ev:
                halt_events_total += n_halts
                resolved_exits_total += n_res
                all_unresolved_exits.extend(unres)

        all_sim_dates.extend(period_dates)

        # --- Monthly Cross-Sectional Rank IC, Quintiles & Per-Factor Diagnostics ---
        if day_eq.height >= 10:
            fwd_ret_by_sym: dict[str, float] = {}
            for sym in day_eq["symbol"].to_list():
                s = str(sym)
                if s not in tradable_exec:
                    continue
                comp = 1.0
                for d in period_dates:
                    comp *= 1.0 + ret_lookup.get((d, s), 0.0)
                    event = corporate_exits_map.get(s)
                    terminal = _apply_terminal_return(
                        d, last_bar_date_by_sym.get(s), event[:2] if event else None, bt.unresolved_exit_return
                    )
                    if terminal is not None:
                        comp *= 1.0 + terminal[0]
                        break
                fwd_ret_by_sym[s] = comp - 1.0

            scores: list[float] = []
            fwd_rets: list[float] = []
            ranks: list[int] = []
            for row in day_eq.select(["symbol", "composite_score", "score_rank"]).iter_rows():
                s = str(row[0])
                if s not in fwd_ret_by_sym or row[1] is None or row[2] is None:
                    continue
                scores.append(float(row[1]))
                fwd_rets.append(fwd_ret_by_sym[s])
                ranks.append(int(row[2]))

            n_eval = len(scores)
            if n_eval >= 10:
                corr, _ = spearmanr(scores, fwd_rets)
                if not math.isnan(corr):
                    ic_rows.append(
                        {
                            "signal_date": sig_d,
                            "exec_start": exec_start,
                            "exec_end": exec_end,
                            "n_stocks": n_eval,
                            "rank_ic": float(corr),
                        }
                    )

                order_pairs = sorted(zip(ranks, fwd_rets, strict=True), key=lambda x: x[0])
                q_buckets: dict[int, list[float]] = {q: [] for q in range(1, 6)}
                for pos_i, (_, fr) in enumerate(order_pairs):
                    q = min(5, int((pos_i * 5) // n_eval) + 1)
                    q_buckets[q].append(fr)
                for q in range(1, 6):
                    if q_buckets[q]:
                        quintile_monthly_rets[q].append(float(np.mean(q_buckets[q])))

                for col in present_diag_cols:
                    sub = day_eq.select(["symbol", col]).filter(pl.col(col).is_not_null())
                    pairs = [
                        (float(r[1]), fwd_ret_by_sym[str(r[0])])
                        for r in sub.iter_rows()
                        if str(r[0]) in fwd_ret_by_sym
                    ]
                    if len(pairs) < 15:
                        continue
                    f_ic, _ = spearmanr([p[0] for p in pairs], [p[1] for p in pairs])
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
    # Backward-compatible alias `ew_sp500` -> `ew_sp500_members`
    metrics["ew_sp500"] = metrics["ew_sp500_members"]

    # Sector attribution summary for Stock Buy Ideas
    all_sectors = sorted({s for h in sector_weight_history for s in h})
    sec_rows = []
    for sec in all_sectors:
        ws = [h.get(sec, 0.0) for h in sector_weight_history]
        sec_rows.append(
            {
                "gics_sector": sec,
                "avg_weight": float(np.mean(ws)),
                "max_weight": float(np.max(ws)),
                "pct_months_held": float(np.mean([w > 0 for w in ws])),
            }
        )
    sector_attr_df = (
        pl.DataFrame(sec_rows).sort("avg_weight", descending=True) if sec_rows else pl.DataFrame()
    )
    max_sec_avg = (
        float(
            sector_attr_df.filter(pl.col("gics_sector") != "Cash / SGOV")["avg_weight"].max()
        )
        if not sector_attr_df.filter(pl.col("gics_sector") != "Cash / SGOV").is_empty()
        else 0.0
    )

    attribution = _compute_attribution(
        buy_rets=np.array(daily_series["stock_buy_ideas"], dtype=np.float64),
        spy_rets=np.array(daily_series["spy"], dtype=np.float64),
        members_rets=np.array(daily_series["ew_sp500_members"], dtype=np.float64),
        eligible_rets=np.array(daily_series["ew_eligible"], dtype=np.float64),
        rf_rets=rf_arr,
        max_sector_avg_w=max_sec_avg,
    )

    # Unresolved exit sensitivity bounds (-30% and -100% haircut on each unresolved exit)
    buy_base_eq = float(np.prod(1.0 + np.array(daily_series["stock_buy_ideas"], dtype=np.float64)))
    years = max(len(all_sim_dates) / 252.0, 1.0 / 252.0)

    def _stress_cagr(target_exit_ret: float) -> float:
        delta = target_exit_ret - bt.unresolved_exit_return
        eq_adj = buy_base_eq
        for u in all_unresolved_exits:
            eq_adj *= max(0.0, 1.0 + float(u["weight_at_exit"]) * delta)
        return float(eq_adj ** (1.0 / years) - 1.0) if eq_adj > 0 else -1.0

    audit = ExecutionAndCoverageAudit(
        membership_mode=mem_mode,
        pit_coverage_start=str(pit_cs) if pit_cs else None,
        pit_coverage_end=str(pit_ce) if pit_ce else None,
        avg_seed_members=round(float(np.mean(seed_member_counts)), 1)
        if seed_member_counts
        else None,
        avg_members_with_prices=round(float(np.mean(members_with_px_counts)), 1)
        if members_with_px_counts
        else 0.0,
        avg_eligible_equities=round(float(np.mean(eligible_counts)), 1)
        if eligible_counts
        else 0.0,
        avg_member_price_coverage_pct=round(float(np.mean(coverage_pcts)), 2)
        if coverage_pcts
        else None,
        min_member_price_coverage_pct=round(float(np.min(coverage_pcts)), 2)
        if coverage_pcts
        else None,
        unfilled_entries_count=unfilled_entries_total,
        halt_events_count=halt_events_total,
        resolved_exits_count=resolved_exits_total,
        unresolved_exits_count=len(all_unresolved_exits),
        buy_cagr_if_unresolved_minus_30pct=_stress_cagr(-0.30),
        buy_cagr_if_unresolved_minus_100pct=_stress_cagr(-1.00),
    )

    unresolved_df = (
        pl.DataFrame(all_unresolved_exits)
        if all_unresolved_exits
        else pl.DataFrame(
            schema={
                "symbol": pl.String,
                "security_id": pl.String,
                "entry_date": pl.Date,
                "last_bar_date": pl.Date,
                "exit_detected_date": pl.Date,
                "rebalance_end": pl.Date,
                "weight_at_exit": pl.Float64,
            }
        )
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
    if mem_mode == "pit":
        cov_txt = (
            f"avg {audit.avg_member_price_coverage_pct}% (min {audit.min_member_price_coverage_pct}%)"
            if audit.avg_member_price_coverage_pct is not None
            else "n/a"
        )
        provider_note = (
            f"Membership mode: PIT historical seed (`{audit.pit_coverage_start}` to `{audit.pit_coverage_end}`); "
            f"price provider: {', '.join(providers)}; monthly price coverage of historical members: {cov_txt}. "
            "The members benchmark holds only historical constituents with usable prices. "
            "Historical sector classifications are unavailable; today's classifications and "
            "a former-member placeholder can affect sector limits and sector-neutral scores."
        )
    else:
        provider_note = (
            f"Membership mode: CURRENT S&P 500 snapshot; price provider: {', '.join(providers)}. "
            "Historical returns reflect current constituents (survivorship bias); compare against "
            "`ew_sp500_members`, `ew_eligible`, and PIT membership mode."
        )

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
        attribution=attribution,
        sector_attribution=sector_attr_df,
        audit=audit,
        unresolved_exits=unresolved_df,
        provider_note=provider_note,
    )
