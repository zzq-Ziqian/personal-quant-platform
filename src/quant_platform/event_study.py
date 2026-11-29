"""Conservative event studies on public disclosures and point-in-time equity eligibility."""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from collections import Counter, deque
from datetime import date, timedelta
from pathlib import Path

import polars as pl
from scipy.stats import t as student_t

from quant_platform.backtest.engine import _tradable_bars
from quant_platform.config import PlatformConfig
from quant_platform.features.momentum import compute_features
from quant_platform.ingest.membership import KNOWN_TICKER_ALIASES, resolve_canonical_symbol
from quant_platform.ingest.signal_sources import TABLES
from quant_platform.storage import LakehouseStore

HORIZONS = (1, 5, 20)
INSIDER_TREATMENT = "dip + insider cluster"


def match_issuer_events(events: pl.DataFrame, issuers: pl.DataFrame) -> pl.DataFrame:
    """Require an issuer CIK and a dated symbol match before using local prices."""
    by_cik = events.join(issuers.select("issuer_cik").unique(), on="issuer_cik", how="semi")
    alias_symbols = {alias.alias_symbol for alias in KNOWN_TICKER_ALIASES}
    aliases = (
        by_cik.filter(pl.col("symbol").is_in(alias_symbols))
        .select("symbol", "available_date").unique()
    )
    if not aliases.is_empty():
        canonical = [resolve_canonical_symbol(sym, day)[0] for sym, day in aliases.iter_rows()]
        by_cik = by_cik.join(
            aliases.with_columns(pl.Series("canonical", canonical)),
            on=["symbol", "available_date"], how="left",
        ).with_columns(pl.coalesce(["canonical", "symbol"]).alias("symbol")).drop("canonical")
    return by_cik.join(issuers, on=["symbol", "issuer_cik"], how="semi")


def insider_clusters(purchases: pl.DataFrame, sessions: list[date]) -> pl.DataFrame:
    """Trigger at most once per issuer per 30 days when two buyers and $100k are observed."""
    rows = []
    for (symbol,), company in purchases.sort("available_date").group_by("symbol"):
        window: deque[tuple[date, str, float]] = deque()
        owners: Counter[str] = Counter()
        total = 0.0
        last_signal = None
        for (filing_day,), batch in company.group_by("available_date", maintain_order=True):
            floor = filing_day - timedelta(days=29)
            while window and window[0][0] < floor:
                _, owner, dollars = window.popleft()
                owners[owner] -= 1
                if not owners[owner]:
                    del owners[owner]
                total -= dollars
            for owner, dollars in batch.select("owner_cik", "notional").iter_rows():
                window.append((filing_day, owner, dollars))
                owners[owner] += 1
                total += dollars
            if len(owners) < 2 or total < 100_000 or (last_signal is not None and last_signal >= floor):
                continue
            position = bisect_right(sessions, filing_day)
            if 0 < position < len(sessions):
                rows.append((symbol, sessions[position - 1], filing_day, len(owners), total))
                last_signal = filing_day
    return pl.DataFrame(rows, schema={
        "symbol": pl.String, "signal_date": pl.Date, "available_date": pl.Date,
        "buyers": pl.Int64, "cluster_notional": pl.Float64,
    }, orient="row").unique(["symbol", "signal_date"], keep="last")


def session_outcomes(
    candidates: pl.DataFrame, prices: pl.DataFrame, sessions: list[date], cost_bps: float,
) -> pl.DataFrame:
    """Enter at the next close. Missing exact entry or exit marks produce missing outcomes."""
    maps = []
    for horizon in HORIZONS:
        maps.extend(
            (session, sessions[i + 1], sessions[i + 1 + horizon], horizon)
            for i, session in enumerate(sessions[: -(horizon + 1)])
        )
    schedule = pl.DataFrame(maps, schema={
        "signal_date": pl.Date, "entry_date": pl.Date, "exit_date": pl.Date, "sessions": pl.Int64,
    }, orient="row")
    marks = _tradable_bars(prices).select("date", "symbol", "adj_close")
    spy = marks.filter(pl.col("symbol") == "SPY").drop("symbol")
    output = candidates.join(schedule, on="signal_date", how="left")
    for point in ("entry", "exit"):
        day = f"{point}_date"
        output = output.join(
            marks.rename({"date": day, "adj_close": f"stock_{point}"}), on=["symbol", day], how="left",
        ).join(spy.rename({"date": day, "adj_close": f"spy_{point}"}), on=day, how="left")
    fee_factor = (1.0 - cost_bps / 10_000) ** 2
    return output.with_columns(
        ((pl.col("stock_exit") / pl.col("stock_entry")) * fee_factor
         - pl.col("spy_exit") / pl.col("spy_entry")).alias("net_excess_vs_spy")
    )


def _run_insider(
    events: pl.DataFrame, eligible: pl.DataFrame, issuers: pl.DataFrame, sessions: list[date],
) -> tuple[pl.DataFrame, dict]:
    purchases = events.filter(
        (pl.col("code") == "P") & pl.col("owner_cik").is_not_null()
        & ~pl.col("planned_10b5_1").fill_null(False)
        & pl.col("owner_role").str.contains(r"(?i)(director|officer)")
        & pl.col("security_title").str.contains(r"(?i)(common stock|ordinary shares)")
        & ~pl.col("security_title").str.contains(r"(?i)(preferred|restricted|depositary|unit)")
    )
    matched = match_issuer_events(purchases, issuers)
    clusters = insider_clusters(matched, sessions)
    # A crossing triggers the study. Exclude recent insider purchasers from the dip-only control.
    latest_purchase = matched.select("symbol", pl.col("available_date").alias("last_purchase")).unique()
    information_window = pl.DataFrame({
        "signal_date": sessions[:-1],
        "info_through": [session - timedelta(days=1) for session in sessions[1:]],
    })
    dip = eligible.filter(pl.col("ret_1m") <= -0.05).join(information_window, on="signal_date", how="inner")
    treated = dip.join(clusters, on=["symbol", "signal_date"], how="inner")
    match_keys = ["signal_date", "gics_sector"]
    treated_sectors = treated.filter(pl.col("gics_sector") != "Former S&P 500").select(match_keys).unique()
    controls = (
        dip.join(treated_sectors, on=match_keys, how="semi")
        .sort("info_through")
        .join_asof(
            latest_purchase.sort("last_purchase"), left_on="info_through", right_on="last_purchase",
            by="symbol", check_sortedness=False,
        )
        .filter(
            pl.col("last_purchase").is_null()
            | ((pl.col("info_through") - pl.col("last_purchase")).dt.total_days() >= 30)
        )
        .join(treated.select("symbol", "signal_date"), on=["symbol", "signal_date"], how="anti")
    )
    return pl.concat([
        treated.with_columns(pl.lit(INSIDER_TREATMENT).alias("cohort")),
        controls.with_columns(pl.lit("dip only, same date and sector").alias("cohort")),
    ], how="diagonal_relaxed"), {
        "eligible_purchase_filter_rows": purchases.height, "verified_issuer_matches": matched.height,
        "unmapped_rows": purchases.height - matched.height, "cluster_crossings": clusters.height,
        "cluster_dips": treated.height, "control_candidates": controls.height,
        "mapped_purchases_with_unknown_plan_status": matched["planned_10b5_1"].null_count(),
    }


def _run_earnings(
    events: pl.DataFrame, eligible: pl.DataFrame, issuers: pl.DataFrame,
    prices: pl.DataFrame, sessions: list[date],
) -> tuple[pl.DataFrame, dict]:
    matched = match_issuer_events(events, issuers)
    # Daily data cannot execute at the timestamp. Classify using the first reaction close.
    dated = matched.rename({"first_tradeable_session": "signal_date"}).join(
        eligible.drop("ret_1m"), on=["symbol", "signal_date"], how="inner"
    )
    # Multiple 8-Ks for the same issuer/session form one opportunity.
    dated = dated.sort("announced_at").unique(["symbol", "signal_date"], keep="first")
    marks = _tradable_bars(prices).select("symbol", "date", "adj_close")
    prior = pl.DataFrame({"signal_date": sessions[1:], "previous_date": sessions[:-1]})
    dates = dated.join(prior, on="signal_date", how="inner")
    for point, day in (("now", "signal_date"), ("prev", "previous_date")):
        dates = dates.join(marks.rename({"date": day, "adj_close": f"stock_{point}"}), on=["symbol", day], how="left")
        dates = dates.join(
            marks.filter(pl.col("symbol") == "SPY").drop("symbol")
            .rename({"date": day, "adj_close": f"spy_{point}"}),
            on=day, how="left",
        )
    cohort = dates.with_columns(
        (pl.col("stock_now") / pl.col("stock_prev") - pl.col("spy_now") / pl.col("spy_prev")).alias("reaction")
    ).filter(pl.col("reaction").is_finite()).with_columns(
        pl.when(pl.col("reaction") >= 0.02).then(pl.lit("earnings reaction +2pp or more"))
        .otherwise(pl.lit("other earnings reactions")).alias("cohort")
    )
    return cohort, {
        "source_events": events.height, "verified_issuer_matches": matched.height,
        "unmapped_events": events.height - matched.height, "eligible_announcement_sessions": dated.height,
        "missing_reaction_prices": dated.height - cohort.height,
    }


def _monthly_cluster_uncertainty(groups: pl.DataFrame) -> pl.DataFrame:
    """Exploratory standard errors clustered by the signal month."""
    outcomes = groups.with_columns((pl.col("cluster") - pl.col("control")).alias("difference")).drop_nulls(
        ["difference", "sessions"]
    )
    rows = []
    for (period, horizon), sample in outcomes.group_by("period", "sessions"):
        mean = sample["difference"].mean()
        counts = sample.with_columns(
            pl.col("signal_date").dt.truncate("1mo").alias("month")
        ).group_by("month").agg((pl.col("difference") - mean).sum().alias("residual"))
        blocks = counts.height
        if blocks < 2:
            rows.append((period, horizon, blocks, None, None))
            continue
        residual_sum_squares = (counts["residual"] ** 2).sum()
        se = math.sqrt((blocks / (blocks - 1)) * residual_sum_squares) / sample.height
        margin = float(student_t.ppf(0.975, df=blocks - 1)) * se
        rows.append((period, horizon, blocks, mean - margin, mean + margin))
    return pl.DataFrame(rows, schema={
        "period": pl.String, "sessions": pl.Int64, "months": pl.Int64,
        "ci95_low": pl.Float64, "ci95_high": pl.Float64,
    }, orient="row")



def _study_inputs(store: LakehouseStore, manifest: dict) -> dict[str, pl.DataFrame]:
    frames = {}
    for source in ("form4", "earnings", "cboe", "sec_issuers"):
        path = store.paths.curated_dir / f"{TABLES[source]}.parquet"
        if not path.exists():
            continue
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
            handle.seek(0)
            frame = pl.read_parquet(handle)
        manifest["inputs"][TABLES[source]] = {"path": str(path), "sha256": digest, "rows": frame.height}
        frames[source] = frame
    return frames


def _study_issuers(universe: pl.DataFrame, inputs: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Corroborate still-listed former members using SEC ticker data and two dated event feeds."""
    known = universe.filter(pl.col("asset_class") == "equity").select(
        "symbol", pl.col("cik").alias("issuer_cik")
    ).drop_nulls().unique()
    if not {"sec_issuers", "form4", "earnings"} <= inputs.keys():
        return known
    keys = ["symbol", "issuer_cik"]
    former = universe.filter(pl.col("gics_sector") == "Former S&P 500").select("symbol")
    candidates = inputs["sec_issuers"].select(keys).join(former, on="symbol", how="semi")
    for source in ("form4", "earnings"):
        evidence = inputs[source].select(keys).unique()
        unambiguous = evidence.group_by("symbol").len().filter(pl.col("len") == 1).select("symbol")
        candidates = candidates.join(evidence.join(unambiguous, on="symbol", how="semi"), on=keys, how="semi")
    return pl.concat([known, candidates]).unique()



def run_signal_studies(
    cfg: PlatformConfig, store: LakehouseStore, holdout_start: date, start: date,
) -> Path:
    tables, manifest = store.read_research_inputs()
    prices = tables["daily_prices"]
    membership = tables.get("pit_sp500_membership")
    if membership is None or membership.is_empty():
        raise ValueError("Run pq ingest-membership before evaluating historical stock signals.")
    feature_cfg = cfg.features.model_copy(update={"membership_mode": "pit"})
    features = compute_features(
        prices, tables["universe"], feature_cfg,
        pit_fundamentals=tables.get("pit_fundamentals"), pit_membership=membership,
    )
    # Work on the stock sample with an observed trading calendar and point-in-time eligibility.
    eligible = features.filter(
        (pl.col("asset_class") == "equity") & pl.col("is_eligible") & (pl.col("date") >= start)
    ).select("symbol", pl.col("date").alias("signal_date"), "gics_sector", "ret_1m")
    inputs = _study_inputs(store, manifest)
    issuers = _study_issuers(tables["universe"], inputs)
    former = tables["universe"].filter(pl.col("gics_sector") == "Former S&P 500").select("symbol")
    eligible_former = eligible.select("symbol").unique().join(former, on="symbol", how="semi")
    sessions = sorted(_tradable_bars(prices).filter(pl.col("symbol") == "SPY")["date"].unique().to_list())
    if len(sessions) < max(HORIZONS) + 2:
        raise ValueError("Insufficient SPY sessions for 20-session signal outcomes.")

    diagnostics = {"issuer_coverage": {
        "former_members_with_eligible_price_rows": eligible_former.height,
        "former_members_with_corroborated_cik": issuers.join(eligible_former, on="symbol", how="semi").height,
    }}
    results = []
    study_sources = {"form4": _run_insider, "earnings": _run_earnings}
    for source, study in study_sources.items():
        if source not in inputs:
            diagnostics[source] = {"skipped": "No curated table. Run pq ingest-signal-data."}
            continue
        events = inputs[source]
        candidates, checks = study(events, eligible, issuers, sessions) if source == "form4" else study(
            events, eligible, issuers, prices, sessions
        )
        former_candidates = candidates.join(former, on="symbol", how="semi")
        former_events = former_candidates.filter(
            pl.col("cohort") == INSIDER_TREATMENT
        ) if source == "form4" else former_candidates
        diagnostics[source] = {
            **checks,
            "former_member_candidates": former_candidates.height,
            "former_member_event_candidates": former_events.height,
            "former_members_with_event_candidates": former_events["symbol"].n_unique(),
        }
        results.append(session_outcomes(candidates, prices, sessions, cfg.backtest.cost_bps_per_side).with_columns(
            pl.lit(source).alias("source")
        ))
    if not results:
        raise ValueError("No event datasets found. Run pq ingest-signal-data.")

    detail = pl.concat(results, how="diagonal_relaxed").with_columns(
        pl.when(pl.col("signal_date") >= holdout_start).then(pl.lit("later"))
        .otherwise(pl.lit("earlier")).alias("period")
    )
    if "cboe" in inputs:
        cboe = inputs["cboe"]
        vol = cboe.filter(pl.col("series").is_in(["VIX", "VIX3M"])).pivot(
            on="series", index="observation_date", values="value"
        ).rename({"observation_date": "signal_date"})
        detail = detail.join(vol, on="signal_date", how="left").with_columns(
            pl.when(pl.col("VIX").is_null() | pl.col("VIX3M").is_null()).then(pl.lit("unknown"))
            .when((pl.col("VIX") >= 25) | (pl.col("VIX") >= pl.col("VIX3M"))).then(pl.lit("stress"))
            .otherwise(pl.lit("calm")).alias("regime")
        )
    else:
        detail = detail.with_columns(pl.lit("unknown").alias("regime"))

    # Pair on information available at entry. Preserve missing exits in the candidate denominator.
    # Former members without a known sector remain visible as unpaired outcomes.
    paired = (
        detail.filter((pl.col("source") == "form4") & (pl.col("gics_sector") != "Former S&P 500"))
        .group_by("signal_date", "gics_sector").agg(pl.col("cohort").n_unique().alias("cohorts"))
        .filter(pl.col("cohorts") == 2).drop("cohorts")
    )
    included = pl.concat([
        detail.filter(pl.col("source") != "form4"),
        detail.filter(pl.col("source") == "form4").join(
            paired, on=["signal_date", "gics_sector"], how="semi"
        ),
    ], how="diagonal_relaxed")
    summary = included.group_by("source", "cohort", "period", "sessions").agg(
        pl.len().alias("candidates"),
        pl.col("net_excess_vs_spy").count().alias("realized"),
        pl.col("net_excess_vs_spy").mean().alias("mean_net_excess"),
        (pl.col("net_excess_vs_spy") > 0).mean().alias("positive_fraction"),
    ).sort("source", "period", "sessions", "cohort")
    by_regime = included.group_by("source", "cohort", "period", "sessions", "regime").agg(
        pl.col("net_excess_vs_spy").count().alias("realized"),
        pl.col("net_excess_vs_spy").mean().alias("mean_net_excess"),
    ).sort("source", "cohort", "period", "sessions", "regime")

    # Give each same-day, same-sector comparison equal weight.
    is_cluster = pl.col("cohort") == INSIDER_TREATMENT
    matched_groups = (
        included.filter(pl.col("source") == "form4")
        .group_by("signal_date", "gics_sector", "period", "sessions")
        .agg(
            pl.col("net_excess_vs_spy").filter(is_cluster).mean().alias("cluster"),
            pl.col("net_excess_vs_spy").filter(~is_cluster).mean().alias("control"),
        )
    )
    matched = (
        matched_groups.group_by("period", "sessions").agg(
            pl.len().alias("matched_groups"),
            (pl.col("cluster").is_not_null() & pl.col("control").is_not_null()).sum().alias("realized_groups"),
            pl.col("cluster").filter(pl.col("control").is_not_null()).mean().alias("cluster_excess"),
            pl.col("control").filter(pl.col("cluster").is_not_null()).mean().alias("control_excess"),
            (pl.col("cluster") - pl.col("control")).mean().alias("uplift"),
        ).join(
            _monthly_cluster_uncertainty(matched_groups), on=["period", "sessions"], how="left",
        ).sort("period", "sessions")
    )

    out = store.create_run_dir("signal_study")
    store.write_parquet_atomic(detail, out / "event_outcomes.parquet")
    summary.write_csv(out / "summary.csv")
    by_regime.write_csv(out / "by_volatility_regime.csv")
    matched.write_csv(out / "insider_matched_comparison.csv")
    store.write_json(diagnostics, out / "diagnostics.json")
    manifest.update(start=start, holdout_start=holdout_start, cost_bps_per_side=cfg.backtest.cost_bps_per_side)
    store.write_json(manifest, out / "run_manifest.json")
    lines = [
        "# Historical disclosure signal pilot", "",
        f"Earlier/later split at {holdout_start}. Entry at the next SPY session's close after the signal; "
        f"{cfg.backtest.cost_bps_per_side:g} bps per side. Returns are net excess versus SPY.",
        "Insider controls share date and sector with a treated dip; rows are pooled, so events in a "
        "crowded sector/date can receive more weight. Earnings uses price reaction and filing timing only.",
        "", "The study omits unmatched identities and missing fills or exits. Overlapping samples and "
        "missing former constituents limit inference. These are event outcomes, not portfolio returns.",
        "", "## Former-member coverage", "",
        f"{diagnostics['issuer_coverage']['former_members_with_corroborated_cik']} of "
        f"{eligible_former.height} former members with eligible price history have a corroborated issuer ID.",
        *[
            f"- **{source}** — {diagnostics[source].get('former_member_event_candidates', 0):,} event candidates "
            f"across {diagnostics[source].get('former_members_with_event_candidates', 0)} former members."
            for source in study_sources
        ],
        "Former-member insider events without sector data remain unpaired. Their outcomes are in the detail file.",
        "", "| Source | Cohort | Period | Sessions | Observed / candidates | Mean net excess |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in summary.iter_rows(named=True):
        if row["sessions"] is None:
            continue
        excess = f"{row['mean_net_excess']:+.2%}" if row["mean_net_excess"] is not None else "n/a"
        lines.append(
            f"| {row['source']} | {row['cohort']} | {row['period']} | {row['sessions']} | "
            f"{row['realized']:,} / {row['candidates']:,} | {excess} |"
        )
    lines.extend([
        "", "## Insider uplift with equal weight per signal date and sector", "",
        "Approximate 95% intervals cluster by signal month. Outcomes can overlap across month boundaries.",
        "",
        "| Period | Sessions | Realized / matched groups | Cluster | Control | Uplift | 95% interval |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in matched.iter_rows(named=True):
        if row["sessions"] is None:
            continue
        metrics = ["n/a" if row[field] is None else f"{row[field]:+.2%}"
                   for field in ("cluster_excess", "control_excess", "uplift")]
        interval = "n/a" if row["ci95_low"] is None else f"{row['ci95_low']:+.2%} to {row['ci95_high']:+.2%}"
        lines.append(
            f"| {row['period']} | {row['sessions']} | {row['realized_groups']} / {row['matched_groups']} | "
            + " | ".join(metrics) + f" | {interval} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
