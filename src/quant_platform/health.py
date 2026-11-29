"""Auditable data health report across universe, PIT membership, prices, and fundamentals."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl

from quant_platform.storage import LakehouseStore


@dataclass(frozen=True)
class DataHealthReport:
    generated_at_utc: str
    universe_total: int
    sp500_current_count: int
    sp500_historical_only_count: int
    custom_watchlist_only_count: int
    multi_class_issuers: int
    price_rows: int
    price_symbols: int
    price_min_date: str | None
    price_max_date: str | None
    zero_bar_current_sp500: list[str]
    zero_bar_historical_sp500: list[str]
    zero_bar_custom: list[str]
    stale_current_symbols: list[str]
    duplicate_price_keys: int
    non_positive_price_rows: int
    extreme_jump_rows: int
    dividend_events: int
    split_events: int
    pit_membership_present: bool
    pit_coverage_start: str | None
    pit_coverage_end: str | None
    pit_source_sha256: str | None
    pit_monthly_price_coverage_mean_pct: float | None
    pit_monthly_price_coverage_min_pct: float | None
    pit_monthly_price_coverage_latest_pct: float | None
    fundamentals_symbols: int
    fundamentals_rows: int
    fundamentals_min_filed: str | None
    fundamentals_max_filed: str | None


def generate_data_health_report(store: LakehouseStore) -> DataHealthReport:
    """Inspect all curated Parquet tables and produce an auditable health summary."""
    now_iso = datetime.now(UTC).isoformat()

    uni = pl.read_parquet(store.universe_path) if store.universe_path.exists() else pl.DataFrame()
    prices = (
        pl.read_parquet(store.daily_prices_path)
        if store.daily_prices_path.exists()
        else pl.DataFrame()
    )
    pit_mem = (
        pl.read_parquet(store.pit_membership_path)
        if store.pit_membership_path.exists()
        else pl.DataFrame()
    )
    pit_fund = (
        pl.read_parquet(store.pit_fundamentals_path)
        if store.pit_fundamentals_path.exists()
        else pl.DataFrame()
    )

    # Universe & security master breakdown
    if not uni.is_empty():
        has_flags = "is_sp500_current" in uni.columns
        if has_flags:
            sp_cur = uni.filter(pl.col("is_sp500_current"))
            sp_hist_only = uni.filter((~pl.col("is_sp500_current")) & pl.col("is_sp500_historical"))
            cust_only = uni.filter(
                (pl.col("asset_class") == "equity")
                & (~pl.col("is_sp500_current"))
                & (~pl.col("is_sp500_historical"))
            )
        else:
            sp_cur = uni.filter(pl.col("asset_class") == "equity")
            sp_hist_only = uni.head(0)
            cust_only = uni.head(0)

        if "cik" in uni.columns:
            multi_class = (
                uni.filter(pl.col("cik").is_not_null())
                .group_by("cik")
                .len()
                .filter(pl.col("len") > 1)
                .height
            )
        else:
            multi_class = 0
    else:
        sp_cur = pl.DataFrame()
        sp_hist_only = pl.DataFrame()
        cust_only = pl.DataFrame()
        multi_class = 0

    # Price diagnostics
    if not prices.is_empty():
        price_syms = set(prices["symbol"].unique().to_list())
        p_min = prices["date"].min()
        p_max = prices["date"].max()
        dup_keys = prices.height - prices.unique(subset=["symbol", "date"]).height
        non_pos = prices.filter((pl.col("close") <= 0) | (pl.col("adj_close") <= 0)).height

        ret_df = prices.sort(["symbol", "date"]).with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0).alias("_r")
        )
        extreme_jumps = ret_df.filter(pl.col("_r").abs() > 0.50).height
        div_events = (
            prices.filter(pl.col("dividends") > 0).height if "dividends" in prices.columns else 0
        )
        split_events = (
            prices.filter(pl.col("stock_splits") > 0).height
            if "stock_splits" in prices.columns
            else 0
        )

        # Stale current S&P 500 symbols (last bar > 7 calendar days behind p_max)
        cur_syms = set(sp_cur["symbol"].to_list()) if not sp_cur.is_empty() else set()
        last_by_sym = prices.group_by("symbol").agg(pl.col("date").max().alias("last_d"))
        stale_cutoff = p_max - timedelta(days=7) if isinstance(p_max, date) else None
        stale_cur = (
            sorted(
                last_by_sym.filter(
                    pl.col("symbol").is_in(list(cur_syms)) & (pl.col("last_d") < stale_cutoff)
                )["symbol"].to_list()
            )
            if stale_cutoff is not None
            else []
        )
    else:
        price_syms = set()
        p_min, p_max = None, None
        dup_keys = non_pos = extreme_jumps = div_events = split_events = 0
        stale_cur = []

    zero_cur = sorted(
        (set(sp_cur["symbol"].to_list()) if not sp_cur.is_empty() else set()) - price_syms
    )
    zero_hist = sorted(
        (set(sp_hist_only["symbol"].to_list()) if not sp_hist_only.is_empty() else set())
        - price_syms
    )
    zero_cust = sorted(
        (set(cust_only["symbol"].to_list()) if not cust_only.is_empty() else set()) - price_syms
    )

    # PIT Membership monthly price coverage audit (across overlapping price & PIT date span)
    pit_present = not pit_mem.is_empty()
    pit_cs = pit_mem["coverage_start"].min() if pit_present else None
    pit_ce = pit_mem["coverage_end"].max() if pit_present else None
    pit_sha = str(pit_mem["source_sha256"][0]) if pit_present else None
    cov_mean = cov_min = cov_latest = None

    if pit_present and not prices.is_empty() and p_min is not None and p_max is not None:
        member_prices = prices.join(pit_mem.select("symbol").unique(), on="symbol", how="semi")
        member_start = member_prices["date"].min()
        member_end = member_prices["date"].max()
        if member_start is not None and member_end is not None:
            overlap_start = max(member_start, pit_cs)
            overlap_end = min(member_end, pit_ce)
        else:
            overlap_start, overlap_end = p_max, p_min
        if member_start is not None and overlap_start <= overlap_end:
            all_dates = (
                prices.filter((pl.col("date") >= overlap_start) & (pl.col("date") <= overlap_end))
                .select("date")
                .unique()
                .sort("date")["date"]
                .to_list()
            )
            month_ends = [
                d
                for i, d in enumerate(all_dates)
                if i == len(all_dates) - 1
                or (d.year, d.month) != (all_dates[i + 1].year, all_dates[i + 1].month)
            ]
            # Per-date available price symbols
            px_by_date = (
                prices.filter(pl.col("date").is_in(month_ends))
                .group_by("date")
                .agg(pl.col("symbol").unique().alias("syms"))
            )
            px_map = {r["date"]: set(r["syms"]) for r in px_by_date.iter_rows(named=True)}

            cov_pcts: list[float] = []
            for d in month_ends:
                active = set(
                    pit_mem.filter(
                        (pl.col("effective_start") <= d) & (pl.col("effective_end") >= d)
                    )["symbol"].to_list()
                )
                if active:
                    have = len(active & px_map.get(d, set()))
                    cov_pcts.append(100.0 * have / len(active))
            if cov_pcts:
                cov_mean = round(sum(cov_pcts) / len(cov_pcts), 2)
                cov_min = round(min(cov_pcts), 2)
                cov_latest = round(cov_pcts[-1], 2)

    # Fundamentals coverage
    f_syms = pit_fund.select("symbol").n_unique() if not pit_fund.is_empty() else 0
    f_rows = pit_fund.height if not pit_fund.is_empty() else 0
    f_min = str(pit_fund["filed_date"].min()) if not pit_fund.is_empty() else None
    f_max = str(pit_fund["filed_date"].max()) if not pit_fund.is_empty() else None

    return DataHealthReport(
        generated_at_utc=now_iso,
        universe_total=uni.height,
        sp500_current_count=sp_cur.height,
        sp500_historical_only_count=sp_hist_only.height,
        custom_watchlist_only_count=cust_only.height,
        multi_class_issuers=multi_class,
        price_rows=prices.height,
        price_symbols=len(price_syms),
        price_min_date=str(p_min) if p_min else None,
        price_max_date=str(p_max) if p_max else None,
        zero_bar_current_sp500=zero_cur,
        zero_bar_historical_sp500=zero_hist,
        zero_bar_custom=zero_cust,
        stale_current_symbols=stale_cur,
        duplicate_price_keys=dup_keys,
        non_positive_price_rows=non_pos,
        extreme_jump_rows=extreme_jumps,
        dividend_events=div_events,
        split_events=split_events,
        pit_membership_present=pit_present,
        pit_coverage_start=str(pit_cs) if pit_cs else None,
        pit_coverage_end=str(pit_ce) if pit_ce else None,
        pit_source_sha256=pit_sha,
        pit_monthly_price_coverage_mean_pct=cov_mean,
        pit_monthly_price_coverage_min_pct=cov_min,
        pit_monthly_price_coverage_latest_pct=cov_latest,
        fundamentals_symbols=f_syms,
        fundamentals_rows=f_rows,
        fundamentals_min_filed=f_min,
        fundamentals_max_filed=f_max,
    )


def render_data_health_markdown(rep: DataHealthReport) -> str:
    extra_hist = (
        f" ... (+{len(rep.zero_bar_historical_sp500) - 25} more)"
        if len(rep.zero_bar_historical_sp500) > 25
        else ""
    )
    hist_zero_str = (
        ", ".join(rep.zero_bar_historical_sp500[:25]) + extra_hist
        if rep.zero_bar_historical_sp500
        else "None"
    )
    lines = [
        f"# Lakehouse Data Health Report ({rep.generated_at_utc})",
        "",
        "## 1. Universe & Security Master",
        f"- **Total Securities:** {rep.universe_total}",
        f"- **Current S&P 500 Equities:** {rep.sp500_current_count}",
        f"- **Historical-Only S&P 500 Equities (demoted/delisted since start):** "
        f"{rep.sp500_historical_only_count}",
        f"- **Custom Watchlist Non-S&P 500 Equities:** {rep.custom_watchlist_only_count}",
        f"- **Multi-Class Issuers (shared CIK, distinct `security_id`s):** {rep.multi_class_issuers}",
        "",
        "## 2. Daily Prices & Corporate Action Provenance",
        f"- **Rows / Symbols:** {rep.price_rows:,} rows across {rep.price_symbols} symbols "
        f"(`{rep.price_min_date}` to `{rep.price_max_date}`)",
        f"- **Zero-Bar Current S&P 500 Symbols ({len(rep.zero_bar_current_sp500)}):** "
        + (", ".join(rep.zero_bar_current_sp500) if rep.zero_bar_current_sp500 else "None (100% covered)"),
        f"- **Zero-Bar Historical-Only S&P 500 Symbols ({len(rep.zero_bar_historical_sp500)}):** "
        + hist_zero_str,
        f"- **Zero-Bar Custom Watchlist Symbols ({len(rep.zero_bar_custom)}):** "
        + (", ".join(rep.zero_bar_custom) if rep.zero_bar_custom else "None"),
        "- **Stale Current S&P 500 Symbols (>7d behind max date):** "
        + (", ".join(rep.stale_current_symbols) if rep.stale_current_symbols else "None"),
        f"- **Integrity:** duplicates=`{rep.duplicate_price_keys}`, "
        f"non_positive=`{rep.non_positive_price_rows}`, "
        f"extreme_daily_jumps(|r|>50%)=`{rep.extreme_jump_rows}`",
        f"- **Corporate Actions Stored:** dividends=`{rep.dividend_events:,}`, "
        f"stock_splits=`{rep.split_events:,}`",
        "",
        "## 3. Point-in-Time S&P 500 Membership Coverage",
    ]
    if rep.pit_membership_present:
        lines.extend(
            [
                f"- **Seed Coverage Window:** `{rep.pit_coverage_start}` to `{rep.pit_coverage_end}`",
                f"- **Seed File SHA-256:** `{rep.pit_source_sha256}`",
                f"- **Monthly Historical Member Price Coverage (within equity-price history):** "
                f"mean=`{rep.pit_monthly_price_coverage_mean_pct}%`, "
                f"min=`{rep.pit_monthly_price_coverage_min_pct}%`, "
                f"latest=`{rep.pit_monthly_price_coverage_latest_pct}%`",
                "- **Limitation:** Zero-bar historical symbols are primarily delisted/acquired names "
                "absent from free `yfinance`; use `pq backtest` coverage & unresolved-exit diagnostics "
                "when interpreting PIT backtests.",
            ]
        )
    else:
        lines.append("- _PIT membership table not ingested yet. Run `pq ingest-membership`._")

    lines.extend(
        [
            "",
            "## 4. Point-in-Time SEC EDGAR Fundamentals",
            f"- **Coverage:** {rep.fundamentals_rows:,} PIT filing snapshots across "
            f"{rep.fundamentals_symbols} equities (`{rep.fundamentals_min_filed}` to `{rep.fundamentals_max_filed}`)",
            "",
        ]
    )
    return "\n".join(lines)


def save_data_health_artifacts(rep: DataHealthReport, store: LakehouseStore) -> Path:
    run_dir = store.create_run_dir("health")
    (run_dir / "data_health_report.md").write_text(
        render_data_health_markdown(rep), encoding="utf-8"
    )
    store.write_json(asdict(rep), run_dir / "data_health.json")
    return run_dir
