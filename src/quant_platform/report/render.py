"""Render readable Markdown & CSV reports for Signal Memos and Backtest Tearsheets."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from quant_platform.backtest.engine import BacktestResult
from quant_platform.config import PlatformConfig
from quant_platform.models.ranker import MLWalkForwardResult
from quant_platform.signals.generator import SignalReportData
from quant_platform.storage import LakehouseStore


def _pct(val: float | None, signed: bool = True) -> str:
    if val is None:
        return "-"
    return f"{val * 100:+.1f}%" if signed else f"{val * 100:.1f}%"


def _zscore(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val:+.2f}"


def _delta(val: int | None) -> str:
    if val is None:
        return "new"
    if val > 0:
        return f"+{val}"
    return str(val)


def _render_stock_table(rows, has_fundamentals: bool) -> list[str]:
    out: list[str] = []
    if has_fundamentals:
        out.append(
            "| Status | Ticker | Company | Sector | Rank (Δ) | Score | 12-1M "
            "| OpProf | FCF/A | Qual z | 126d Vol | vs 200d SMA | Close |"
        )
        out.append(
            "| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for r in rows:
            out.append(
                f"| {r['status']} | `{r['symbol']}` | {r['security_name']} | {r['gics_sector']} | "
                f"#{r['score_rank']} ({_delta(r['rank_delta'])}) | {r['composite_score']:+.2f} | "
                f"{_pct(r['mom_12_1'])} | {_pct(r['op_profitability'], signed=False)} | "
                f"{_pct(r['fcf_to_assets'])} | {_zscore(r['quality_composite'])} | "
                f"{_pct(r['vol_126d'], signed=False)} | {_pct(r['dist_sma_200'])} | "
                f"${r['close']:.2f} |"
            )
    else:
        out.append(
            "| Status | Ticker | Company | Sector | Rank (Δ) | Score | 12-1M "
            "| 126d Vol | vs 200d SMA | Close | Rationale |"
        )
        out.append(
            "| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |"
        )
        for r in rows:
            out.append(
                f"| {r['status']} | `{r['symbol']}` | {r['security_name']} | {r['gics_sector']} | "
                f"#{r['score_rank']} ({_delta(r['rank_delta'])}) | {r['composite_score']:+.2f} | "
                f"{_pct(r['mom_12_1'])} | {_pct(r['vol_126d'], signed=False)} | "
                f"{_pct(r['dist_sma_200'])} | ${r['close']:.2f} | {r['reason']} |"
            )
    return out


def render_signal_markdown(data: SignalReportData, cash_etf: str = "SGOV") -> str:
    lines: list[str] = [
        f"# Buy / Sell Signal Memo — {data.as_of_date.isoformat()}",
        "",
        f"- **As-of Date:** `{data.as_of_date.isoformat()}`"
        + (f" (compared vs. `{data.prior_date.isoformat()}`)" if data.prior_date else ""),
        f"- **Eligible S&P 500 Stocks:** {data.eligible_equity_count}"
        + (" (with PIT SEC EDGAR fundamentals)" if data.has_fundamentals else " (price/risk only)"),
        f"- **Cash / Risk-Free Hurdle ({cash_etf} / {data.rf_source}):** "
        f"{_pct(data.rf_12m_hurdle, signed=True)} (trailing 12M)",
        "- **Note:** Research ideas only — review alongside fundamentals, valuation, "
        "and personal tax/risk constraints before trading.",
        "",
    ]

    # Index ETFs
    lines.append("## 1. Broad Index ETF Ideas")
    lines.append("")
    if data.index_etf_ideas.is_empty():
        lines.append("_No eligible index ETFs on this date._")
    else:
        lines.append(
            f"| Action | Ticker | Name | Rank (Δ) | 12-1M | vs {cash_etf} "
            "| vs 200d SMA | 126d Vol | Close | Rationale |"
        )
        lines.append("| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for r in data.index_etf_ideas.iter_rows(named=True):
            lines.append(
                f"| **{r['action']}** | `{r['symbol']}` | {r['security_name']} | "
                f"#{r['score_rank']} ({_delta(r['rank_delta'])}) | "
                f"{_pct(r['mom_12_1'])} | {_pct(r['excess_mom_vs_cash'])} | "
                f"{_pct(r['dist_sma_200'])} | {_pct(r['vol_126d'], signed=False)} | "
                f"${r['close']:.2f} | {r['reason']} |"
            )
    lines.append("")

    # Sector ETFs
    lines.append("## 2. Sector ETF Ideas")
    lines.append("")
    if data.sector_etf_ideas.is_empty():
        lines.append("_No eligible sector ETFs on this date._")
    else:
        lines.append(
            f"| Action | Ticker | Sector ETF | Rank (Δ) | 12-1M | vs {cash_etf} | vs 200d SMA | 126d Vol | Close |"
        )
        lines.append("| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |")
        for r in data.sector_etf_ideas.iter_rows(named=True):
            lines.append(
                f"| **{r['action']}** | `{r['symbol']}` | {r['security_name']} | "
                f"#{r['score_rank']} ({_delta(r['rank_delta'])}) | "
                f"{_pct(r['mom_12_1'])} | {_pct(r['excess_mom_vs_cash'])} | "
                f"{_pct(r['dist_sma_200'])} | {_pct(r['vol_126d'], signed=False)} | "
                f"${r['close']:.2f} |"
            )
    lines.append("")

    # Individual S&P 500 Stock BUY Ideas
    lines.append("## 3. S&P 500 Individual Stock — BUY Ideas")
    lines.append("")
    if data.stock_buy_ideas.is_empty():
        lines.append("_No S&P 500 stocks passed the BUY criteria on this date._")
    else:
        lines.extend(
            _render_stock_table(
                data.stock_buy_ideas.iter_rows(named=True),
                has_fundamentals=data.has_fundamentals,
            )
        )
    lines.append("")

    # Exited Prior BUY List
    lines.append("## 4. Dropped From Prior Month's BUY List")
    lines.append("")
    if data.stock_buy_exits.is_empty():
        lines.append("_None (no prior month comparison or no exits)._")
    else:
        lines.append("| Ticker | Company | Sector | Prior Rank | Current Rank | 12-1M | Reason |")
        lines.append("| :--- | :--- | :--- | :---: | :---: | ---: | :--- |")
        for r in data.stock_buy_exits.iter_rows(named=True):
            cur_rk = f"#{r['current_rank']}" if r["current_rank"] is not None else "n/a"
            pr_rk = f"#{r['prior_rank']}" if r["prior_rank"] is not None else "-"
            lines.append(
                f"| `{r['symbol']}` | {r['security_name']} | {r['gics_sector']} | "
                f"{pr_rk} | {cur_rk} | {_pct(r['mom_12_1'])} | {r['reason']} |"
            )
    lines.append("")

    # Individual S&P 500 Stock SELL / AVOID Ideas
    lines.append("## 5. S&P 500 Individual Stock — SELL / AVOID Ideas")
    lines.append("")
    if data.stock_sell_ideas.is_empty():
        lines.append("_No S&P 500 stocks flagged for SELL / AVOID on this date._")
    else:
        lines.extend(
            _render_stock_table(
                data.stock_sell_ideas.iter_rows(named=True),
                has_fundamentals=data.has_fundamentals,
            )
        )
    lines.append("")
    return "\n".join(lines)


def save_signal_artifacts(
    data: SignalReportData,
    cfg: PlatformConfig,
    store: LakehouseStore,
    manifest: dict | None = None,
) -> Path:
    """Persist immutable signal memo (Markdown + CSVs + config snapshot) under data/runs/."""
    run_dir = store.create_run_dir(f"signal_{data.as_of_date.isoformat()}")
    md = render_signal_markdown(data, cash_etf=cfg.universe.cash_etf)
    (run_dir / "signal_report.md").write_text(md, encoding="utf-8")

    if not data.stock_buy_ideas.is_empty():
        data.stock_buy_ideas.write_csv(run_dir / "stock_buy_ideas.csv")
    if not data.stock_sell_ideas.is_empty():
        data.stock_sell_ideas.write_csv(run_dir / "stock_sell_ideas.csv")
    if not data.stock_buy_exits.is_empty():
        data.stock_buy_exits.write_csv(run_dir / "stock_buy_exits.csv")
    if not data.index_etf_ideas.is_empty():
        data.index_etf_ideas.write_csv(run_dir / "index_etf_ideas.csv")
    if not data.sector_etf_ideas.is_empty():
        data.sector_etf_ideas.write_csv(run_dir / "sector_etf_ideas.csv")

    store.write_json(cfg.model_dump(mode="json"), run_dir / "config_snapshot.json")
    store.write_json(
        (manifest or {}) | {"run_type": "signal", "as_of_date": data.as_of_date.isoformat()},
        run_dir / "run_manifest.json",
    )
    return run_dir


def render_backtest_markdown(result: BacktestResult, cfg: PlatformConfig) -> str:
    bt = cfg.backtest
    sec_note = f", Max {bt.max_stocks_per_sector}/sector" if bt.max_stocks_per_sector else ""
    label_map = {
        "stock_buy_ideas": f"Stock Buy Ideas (Top {bt.stock_top_n}, Hold <= {bt.hysteresis_hold_rank}{sec_note})",
        "stock_sell_ideas": f"Stock Sell Ideas (Bottom {bt.stock_top_n})",
        "etf_buy_ideas": f"ETF Buy Ideas (Top {bt.etf_top_n} Dual Momentum)",
        "ew_sp500_members": "EW Priced S&P 500 Members",
        "ew_eligible": "EW Historically Eligible Basket",
        "spy": "SPY (Cap-Weight S&P 500 ETF)",
        "cash_sgov": f"Cash / Risk-Free ({cfg.universe.cash_etf} + {cfg.ingest.fred_rf_series})",
    }

    lines: list[str] = [
        f"# Walk-Forward Backtest & Factor Validation ({result.start_date} to {result.end_date})",
        "",
        f"- **Rebalances:** {result.rebalance_count} monthly periods "
        f"(membership: `{result.audit.membership_mode}`, execution lag: `T+{bt.execution_lag_days}`, "
        f"cost: `{bt.cost_bps_per_side:.0f} bps/side`)",
        f"- **Data Caveat:** {result.provider_note}",
        "",
        "## 1. Strategy vs. Matched Benchmarks (Net of Trading Costs)",
        "",
        "| Strategy / Benchmark | CAGR | Ann. Vol | Sharpe (vs RF) "
        "| Max DD | Calmar | Ann. Turnover | Avg Cash | Total Return |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for key in (
        "stock_buy_ideas",
        "stock_sell_ideas",
        "etf_buy_ideas",
        "ew_sp500_members",
        "ew_eligible",
        "spy",
        "cash_sgov",
    ):
        m = result.metrics[key]
        lines.append(
            f"| **{label_map[key]}** | {_pct(m.cagr)} | {_pct(m.annual_vol, signed=False)} | "
            f"{m.sharpe_vs_rf:.2f} | {_pct(m.max_drawdown)} | {m.calmar:.2f} | "
            f"{_pct(m.annual_turnover, signed=False)} | {_pct(m.avg_cash_weight, signed=False)} | "
            f"{_pct(m.total_return)} |"
        )

    buy_m = result.metrics["stock_buy_ideas"]
    sell_m = result.metrics["stock_sell_ideas"]
    mem_m = result.metrics["ew_sp500_members"]
    elig_m = result.metrics["ew_eligible"]
    attr = result.attribution
    aud = result.audit

    lines.extend(
        [
            "",
            "## 2. Portfolio Attribution, Beta & Coverage Audit",
            "",
            f"- **Buy Ideas vs. EW S&P 500 Members:** CAGR spread `{_pct(buy_m.cagr - mem_m.cagr)}` | "
            f"Active Return `{_pct(attr.active_return_vs_members)}` | IR `{attr.info_ratio_vs_members:+.2f}`",
            f"- **Buy Ideas vs. EW Historically Eligible:** CAGR spread `{_pct(buy_m.cagr - elig_m.cagr)}` | "
            f"Active Return `{_pct(attr.active_return_vs_eligible)}` | IR `{attr.info_ratio_vs_eligible:+.2f}`",
            f"- **Buy Ideas vs. Sell Ideas CAGR Spread:** `{_pct(buy_m.cagr - sell_m.cagr)}`",
            f"- **CAPM vs. SPY:** Ann. Alpha `{_pct(attr.capm_alpha_annual)}` | "
            f"Market Beta `{attr.beta_vs_spy:.2f}` | R² `{attr.r_squared_vs_spy:.2f}` | "
            f"Active IR vs SPY `{attr.info_ratio_vs_spy:+.2f}`",
            f"- **Coverage:** avg members with prices=`{aud.avg_members_with_prices}`, "
            f"avg eligible=`{aud.avg_eligible_equities}`"
            + (
                f", PIT price coverage mean=`{aud.avg_member_price_coverage_pct}%` "
                f"(min=`{aud.min_member_price_coverage_pct}%`, "
                f"seed=`{aud.pit_coverage_start}`..`{aud.pit_coverage_end}`)"
                if aud.avg_member_price_coverage_pct is not None
                else ""
            ),
            f"- **Execution & Exit Integrity:** unfilled_entries=`{aud.unfilled_entries_count}`, "
            f"halts=`{aud.halt_events_count}`, resolved_corporate_exits=`{aud.resolved_exits_count}`, "
            f"unresolved_exits=`{aud.unresolved_exits_count}`",
        ]
    )
    if aud.unresolved_exits_count > 0:
        lines.append(
            f"- **Unresolved Exit Sensitivity:** Buy CAGR=`{_pct(buy_m.cagr)}` "
            f"(at `{_pct(bt.unresolved_exit_return)}` exit) | "
            f"if -30% loss=`{_pct(aud.buy_cagr_if_unresolved_minus_30pct)}` | "
            f"if -100% loss=`{_pct(aud.buy_cagr_if_unresolved_minus_100pct)}`"
        )

    if not result.sector_attribution.is_empty():
        lines.extend(
            [
                "",
                "### Sector Exposure (Stock Buy Ideas Sleeve)",
                "",
                "| GICS Sector | Avg Weight | Max Weight | % Months Held |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for r in result.sector_attribution.head(8).iter_rows(named=True):
            lines.append(
                f"| {r['gics_sector']} | {_pct(r['avg_weight'], signed=False)} | "
                f"{_pct(r['max_weight'], signed=False)} | {_pct(r['pct_months_held'], signed=False)} |"
            )

    lines.extend(
        [
            "",
            "## 3. Composite Cross-Sectional Factor Predictive Power (Monthly Rank IC)",
            "",
            f"- **Months Evaluated:** {result.ic_stats.months}",
            f"- **Mean Monthly Rank IC (Spearman):** `{result.ic_stats.mean_ic:+.4f}`",
            f"- **IC Std Dev:** `{result.ic_stats.std_ic:.4f}`",
            f"- **IC IR (Mean / Std):** `{result.ic_stats.ic_ir:+.2f}`",
            f"- **IC t-stat:** `{result.ic_stats.ic_tstat:+.2f}`",
            f"- **% Positive IC Months:** `{result.ic_stats.pct_positive * 100:.1f}%`",
            "",
            "## 4. Composite Quintile Spread (Q1 Top 20% vs. Q5 Bottom 20%, Gross Monthly Rebalance)",
            "",
        ]
    )

    if result.quintile_summary.is_empty():
        lines.append("_Insufficient cross-sectional breadth for quintile breakdown._")
    else:
        lines.append("| Quintile | Months | Annualized Return | Annualized Vol | Return / Vol |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for r in result.quintile_summary.iter_rows(named=True):
            lines.append(
                f"| {r['quintile']} | {r['months']} | {_pct(r['annualized_return'])} | "
                f"{_pct(r['annualized_vol'], signed=False)} | {r['return_to_vol']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## 5. Per-Factor Diagnostics (Individual Alpha Contribution)",
            "",
        ]
    )
    if result.factor_diagnostics.is_empty():
        lines.append("_No per-factor diagnostics available._")
    else:
        lines.append(
            "| Factor | Months | Mean IC | IC IR | t-stat | % Pos IC "
            "| Q1 Ann. | Q5 Ann. | Q1 - Q5 | Q1 Ret/Vol |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in result.factor_diagnostics.iter_rows(named=True):
            lines.append(
                f"| {r['factor']} | {r['months']} | {r['mean_ic']:+.4f} | {r['ic_ir']:+.2f} | "
                f"{r['ic_tstat']:+.2f} | {r['pct_positive'] * 100:.1f}% | "
                f"{_pct(r['q1_ann_return'])} | {_pct(r['q5_ann_return'])} | "
                f"{_pct(r['q1_minus_q5'])} | {r['q1_ret_to_vol']:.2f} |"
            )
    lines.append("")
    return "\n".join(lines)


def save_backtest_artifacts(
    result: BacktestResult,
    cfg: PlatformConfig,
    store: LakehouseStore,
    manifest: dict | None = None,
) -> Path:
    """Persist backtest tearsheet, returns, attribution, exits, and SHA-256 input manifest."""
    run_dir = store.create_run_dir("backtest")
    md = render_backtest_markdown(result, cfg)
    (run_dir / "backtest_report.md").write_text(md, encoding="utf-8")

    result.daily_returns.write_parquet(run_dir / "daily_returns.parquet", compression="zstd")
    result.monthly_ic.write_csv(run_dir / "monthly_ic.csv")
    if not result.quintile_summary.is_empty():
        result.quintile_summary.write_csv(run_dir / "quintiles.csv")
    if not result.factor_diagnostics.is_empty():
        result.factor_diagnostics.write_csv(run_dir / "factor_diagnostics.csv")
    if not result.sector_attribution.is_empty():
        result.sector_attribution.write_csv(run_dir / "sector_attribution.csv")
    if not result.unresolved_exits.is_empty():
        result.unresolved_exits.write_csv(run_dir / "unresolved_exits.csv")

    summary_json = {
        "start_date": result.start_date.isoformat(),
        "end_date": result.end_date.isoformat(),
        "rebalance_count": result.rebalance_count,
        "provider_note": result.provider_note,
        "ic_stats": asdict(result.ic_stats),
        "attribution": asdict(result.attribution),
        "audit": asdict(result.audit),
        "metrics": {k: asdict(v) for k, v in result.metrics.items()},
    }
    store.write_json(summary_json, run_dir / "metrics.json")
    store.write_json(cfg.model_dump(mode="json"), run_dir / "config_snapshot.json")
    store.write_json(
        (manifest or {}) | {
            "run_type": "backtest",
            "membership_mode": result.audit.membership_mode,
            "start_date": result.start_date.isoformat(),
            "end_date": result.end_date.isoformat(),
        },
        run_dir / "run_manifest.json",
    )
    return run_dir


def render_ml_markdown(ml_res: MLWalkForwardResult, cfg: PlatformConfig) -> str:
    """Render a purged walk-forward ML tearsheet with full OOS, holdout, and feature weights."""
    full_bt = ml_res.full_oos_backtest
    ho_bt = ml_res.holdout_backtest
    win_type = (
        f"rolling {cfg.ml.max_train_months}m"
        if cfg.ml.max_train_months is not None
        else "expanding"
    )
    attr_label = "Ridge Coefficient" if ml_res.model_type == "ridge" else "Pred. Correlation"

    lines: list[str] = [
        f"# Purged Walk-Forward ML Report (`{ml_res.model_type.upper()}`)",
        "",
        f"- **Out-of-Sample Window:** `{full_bt.start_date}` to `{full_bt.end_date}` "
        f"({ml_res.oos_months} monthly OOS rebalances)",
        f"- **Training Protocol:** {win_type} window, min {cfg.ml.min_train_months} months, "
        f"target=`{cfg.ml.target_type}`, strict purge (`exec_end <= signal_date`)",
        f"- **Data Caveat:** {full_bt.provider_note}",
        "",
        "## 1. Full Out-of-Sample Performance (Net of Trading Costs)",
        "",
        "| Strategy / Benchmark | CAGR | Ann. Vol | Sharpe (vs RF) "
        "| Max DD | Calmar | Ann. Turnover | Total Return |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for key, lbl in (
        ("stock_buy_ideas", f"ML Buy Ideas ({ml_res.model_type.upper()})"),
        ("stock_sell_ideas", f"ML Sell Ideas ({ml_res.model_type.upper()})"),
        ("ew_sp500_members", "EW Priced S&P 500 Members"),
        ("ew_eligible", "EW Historically Eligible Basket"),
        ("spy", "SPY (Cap-Weight S&P 500)"),
        ("cash_sgov", f"Cash / Risk-Free ({cfg.universe.cash_etf} + {cfg.ingest.fred_rf_series})"),
    ):
        m = full_bt.metrics[key]
        lines.append(
            f"| **{lbl}** | {_pct(m.cagr)} | {_pct(m.annual_vol, signed=False)} | "
            f"{m.sharpe_vs_rf:.2f} | {_pct(m.max_drawdown)} | {m.calmar:.2f} | "
            f"{_pct(m.annual_turnover, signed=False)} | {_pct(m.total_return)} |"
        )

    ic = full_bt.ic_stats
    attr = full_bt.attribution
    lines.extend(
        [
            "",
            f"- **Full OOS Monthly Rank IC:** `{ic.mean_ic:+.4f}` "
            f"(IR `{ic.ic_ir:+.2f}`, t-stat `{ic.ic_tstat:+.2f}`, % positive `{ic.pct_positive * 100:.1f}%`)",
            f"- **CAPM vs. SPY:** Ann. Alpha `{_pct(attr.capm_alpha_annual)}` | "
            f"Beta `{attr.beta_vs_spy:.2f}` | R² `{attr.r_squared_vs_spy:.2f}`",
            f"- **ML Audit:** scored=`{ml_res.total_candidates_scored:,}`, "
            f"missing_oos_predictions=`{ml_res.missing_oos_predictions}` (strict ML-only, zero rule fallback), "
            f"unlabeled_training_candidates=`{ml_res.unlabeled_training_candidates}`, "
            f"unresolved_exits=`{full_bt.audit.unresolved_exits_count}`",
            "",
        ]
    )

    if ho_bt is not None:
        ho_ic = ho_bt.ic_stats
        lines.extend(
            [
                f"## 2. Rolling Out-of-Sample Holdout Window (`{ho_bt.start_date}` to `{ho_bt.end_date}`)",
                "",
                "| Strategy / Benchmark | CAGR | Ann. Vol | Sharpe (vs RF) "
                "| Max DD | Ann. Turnover | Total Return |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for key, lbl in (
            ("stock_buy_ideas", f"ML Buy Ideas ({ml_res.model_type.upper()})"),
            ("stock_sell_ideas", f"ML Sell Ideas ({ml_res.model_type.upper()})"),
            ("ew_sp500", "Equal-Weight S&P 500 Universe"),
            ("spy", "SPY (Cap-Weight S&P 500)"),
        ):
            m = ho_bt.metrics[key]
            lines.append(
                f"| **{lbl}** | {_pct(m.cagr)} | {_pct(m.annual_vol, signed=False)} | "
                f"{m.sharpe_vs_rf:.2f} | {_pct(m.max_drawdown)} | "
                f"{_pct(m.annual_turnover, signed=False)} | {_pct(m.total_return)} |"
            )
        lines.extend(
            [
                "",
                f"- **Holdout Monthly Rank IC:** `{ho_ic.mean_ic:+.4f}` "
                f"(IR `{ho_ic.ic_ir:+.2f}`, t-stat `{ho_ic.ic_tstat:+.2f}`, "
                f"% positive `{ho_ic.pct_positive * 100:.1f}%`)",
                "",
            ]
        )

    lines.extend(
        [
            f"## 3. Learned Feature Weights / Attribution ({attr_label} across {ml_res.oos_months} Folds)",
            "",
            "| Feature | Latest | Mean Across Folds | Std | % Positive Folds |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in ml_res.feature_weights.iter_rows(named=True):
        lines.append(
            f"| `{r['feature']}` | {r['latest_weight']:+.4f} | {r['mean_weight']:+.4f} | "
            f"{r['std_weight']:.4f} | {r['pct_positive_folds'] * 100:.1f}% |"
        )

    lines.extend(["", "## 4. Full OOS Quintile Spread (Gross Monthly Rebalance)", ""])
    if not full_bt.quintile_summary.is_empty():
        lines.append("| Quintile | Months | Annualized Return | Annualized Vol | Return / Vol |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for r in full_bt.quintile_summary.iter_rows(named=True):
            lines.append(
                f"| {r['quintile']} | {r['months']} | {_pct(r['annualized_return'])} | "
                f"{_pct(r['annualized_vol'], signed=False)} | {r['return_to_vol']:.2f} |"
            )
    lines.append("")
    return "\n".join(lines)


def save_ml_artifacts(
    ml_res: MLWalkForwardResult,
    cfg: PlatformConfig,
    store: LakehouseStore,
    manifest: dict | None = None,
) -> Path:
    """Persist walk-forward ML tearsheet, weights CSV, OOS returns Parquet, and config."""
    run_dir = store.create_run_dir(f"ml_{ml_res.model_type}")
    md = render_ml_markdown(ml_res, cfg)
    (run_dir / "ml_report.md").write_text(md, encoding="utf-8")

    ml_res.feature_weights.write_csv(run_dir / "feature_weights.csv")
    ml_res.full_oos_backtest.daily_returns.write_parquet(
        run_dir / "oos_daily_returns.parquet", compression="zstd"
    )
    ml_res.full_oos_backtest.monthly_ic.write_csv(run_dir / "oos_monthly_ic.csv")
    if not ml_res.full_oos_backtest.quintile_summary.is_empty():
        ml_res.full_oos_backtest.quintile_summary.write_csv(run_dir / "oos_quintiles.csv")

    summary = {
        "model_type": ml_res.model_type,
        "oos_start_date": ml_res.oos_start_date.isoformat(),
        "oos_end_date": ml_res.oos_end_date.isoformat(),
        "oos_months": ml_res.oos_months,
        "full_oos_ic": asdict(ml_res.full_oos_backtest.ic_stats),
        "full_oos_metrics": {k: asdict(v) for k, v in ml_res.full_oos_backtest.metrics.items()},
        "holdout_ic": asdict(ml_res.holdout_backtest.ic_stats) if ml_res.holdout_backtest else None,
        "holdout_metrics": (
            {k: asdict(v) for k, v in ml_res.holdout_backtest.metrics.items()}
            if ml_res.holdout_backtest
            else None
        ),
        "latest_weights": ml_res.latest_weights,
    }
    store.write_json(summary, run_dir / "ml_metrics.json")
    store.write_json(cfg.model_dump(mode="json"), run_dir / "config_snapshot.json")
    store.write_json(
        (manifest or {}) | {
            "run_type": f"ml_{ml_res.model_type}",
            "membership_mode": ml_res.full_oos_backtest.audit.membership_mode,
            "oos_start_date": ml_res.oos_start_date.isoformat(),
            "oos_end_date": ml_res.oos_end_date.isoformat(),
            "missing_oos_predictions": ml_res.missing_oos_predictions,
        },
        run_dir / "run_manifest.json",
    )
    return run_dir
