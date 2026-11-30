"""Click CLI (`pq`) for the Personal Quant Platform."""

from __future__ import annotations

from datetime import date
from functools import wraps
from pathlib import Path

import click
import polars as pl

from quant_platform.backtest.engine import run_backtest
from quant_platform.config import DEFAULT_CONFIG_PATH, load_config
from quant_platform.event_study import run_signal_studies
from quant_platform.features.momentum import build_features, compute_features
from quant_platform.health import (
    generate_data_health_report,
    render_data_health_markdown,
    save_data_health_artifacts,
)
from quant_platform.ingest.fundamentals import ingest_fundamentals
from quant_platform.ingest.membership import ingest_pit_membership
from quant_platform.ingest.prices import PartialRefreshError, ingest_prices
from quant_platform.ingest.risk_free import ingest_risk_free
from quant_platform.ingest.signal_sources import TABLES, ingest_signal_sources
from quant_platform.ingest.universe import build_universe
from quant_platform.live.scanner import analyze_tickers, run_live_scan, scan_watchlist
from quant_platform.models.ranker import run_walkforward_ml, score_dates_with_ml
from quant_platform.report.live_render import (
    render_live_scan_markdown,
    render_ticker_analysis_markdown,
    render_watchlist_markdown,
    save_live_scan_artifacts,
    save_ticker_analysis_artifacts,
    save_watchlist_artifacts,
)
from quant_platform.report.render import (
    render_backtest_markdown,
    render_ml_markdown,
    render_signal_markdown,
    save_backtest_artifacts,
    save_ml_artifacts,
    save_signal_artifacts,
)
from quant_platform.signals.generator import (
    _resolve_as_of_date,
    _resolve_prior_month_date,
    generate_signals,
)
from quant_platform.storage import LakehouseBusy, LakehouseStore


def lakehouse_writer(command):
    @wraps(command)
    def locked(ctx, *args, **kwargs):
        try:
            with ctx.obj["store"].update_lock():
                return command(ctx, *args, **kwargs)
        except LakehouseBusy as exc:
            raise click.ClickException(str(exc)) from exc

    return locked


@click.group()
@click.option(
    "-c",
    "--config",
    "config_path",
    type=click.Path(path_type=Path),
    default=DEFAULT_CONFIG_PATH,
    show_default=True,
    help="Path to platform YAML configuration.",
)
@click.pass_context
def cli(ctx: click.Context, config_path: Path) -> None:
    """Personal Quant Platform — Parquet/DuckDB/Polars research & Buy/Sell ideas CLI."""
    ctx.ensure_object(dict)
    cfg = load_config(config_path)
    store = LakehouseStore(cfg.paths)
    store.ensure_dirs()
    ctx.obj["cfg"] = cfg
    ctx.obj["store"] = store


@cli.command("ingest-membership")
@click.option(
    "--refresh-days",
    type=int,
    default=None,
    help="Re-download raw membership seed if older than N days (0 forces fresh download).",
)
@click.pass_context
@lakehouse_writer
def ingest_membership_cmd(ctx: click.Context, refresh_days: int | None) -> None:
    """Ingest versioned point-in-time S&P 500 membership seed & dated ticker aliases."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    if refresh_days is not None:
        cfg.ingest.pit_membership_refresh_days = refresh_days

    click.echo("Ingesting versioned point-in-time S&P 500 membership seed (fja05680/sp500)...")
    pit_df, meta = ingest_pit_membership(cfg.ingest, store)
    click.echo(
        f"Saved {pit_df.height:,} membership intervals ({meta['unique_securities_all_time']} unique securities, "
        f"coverage {meta['coverage_start']} to {meta['coverage_end']}, sha256={meta['source_sha256'][:12]}...) "
        f"-> {store.pit_membership_path}"
    )
    click.echo(f"Saved dated ticker aliases -> {store.ticker_aliases_path}")


@cli.command("data-health")
@click.option(
    "--print-report/--no-print-report",
    default=True,
    show_default=True,
    help="Print the Markdown data health report to stdout.",
)
@click.pass_context
def data_health_cmd(ctx: click.Context, print_report: bool) -> None:
    """Audit universe, PIT membership coverage, price integrity, corporate actions, and fundamentals."""
    store: LakehouseStore = ctx.obj["store"]
    rep = generate_data_health_report(store)
    run_dir = save_data_health_artifacts(rep, store)
    if print_report:
        click.echo(render_data_health_markdown(rep))
    click.echo(f"Saved data health report -> {run_dir}")


@cli.command("ingest-signal-data")
@click.option("--source", "sources", type=click.Choice(list(TABLES)), multiple=True)
@click.option("--start-year", type=click.IntRange(2006, 2099), default=2015, show_default=True)
@click.option("--alpha-symbol", "alpha_symbols", multiple=True, default=("IBM",))
@click.option("--refresh", is_flag=True, help="Redownload source files instead of using the cached responses.")
@click.option("--replace", is_flag=True, help="Explicitly allow replacing a selected table with narrower coverage.")
@click.pass_context
def ingest_signal_data_cmd(ctx, sources, start_year, alpha_symbols, refresh, replace):
    """Download public signal datasets, validate them, and save a quality report."""
    cfg = ctx.obj["cfg"]
    run = ingest_signal_sources(
        ctx.obj["store"], sources or tuple(TABLES), cfg.ingest.edgar_user_agent,
        start_year, [symbol.upper() for symbol in alpha_symbols], refresh, replace, progress=click.echo,
    )
    click.echo(f"Signal data quality report saved to {run / 'report.md'}")


@cli.command("signal-study")
@click.option("--start", type=click.DateTime(formats=["%Y-%m-%d"]), default="2016-01-01", show_default=True)
@click.option("--holdout-start", type=click.DateTime(formats=["%Y-%m-%d"]), default="2022-01-01", show_default=True)
@click.pass_context
def signal_study_cmd(ctx, start, holdout_start):
    """Evaluate insider clusters and earnings reactions with PIT stock eligibility."""
    try:
        run = run_signal_studies(ctx.obj["cfg"], ctx.obj["store"], holdout_start.date(), start.date())
    except (ValueError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Signal study report saved to {run / 'report.md'}")


@cli.command("ingest-fundamentals")
@click.option("--start", "start_date", type=str, default=None, help="Override start date (YYYY-MM-DD).")
@click.option(
    "--refresh-days",
    type=int,
    default=None,
    help="Re-download raw SEC JSON if older than N days (0 forces full refresh).",
)
@click.pass_context
@lakehouse_writer
def ingest_fundamentals_cmd(
    ctx: click.Context,
    start_date: str | None,
    refresh_days: int | None,
) -> None:
    """Ingest point-in-time 10-K/10-Q fundamentals from free SEC EDGAR XBRL API."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    if not store.universe_path.exists():
        raise click.ClickException(
            f"Missing {store.universe_path}. Run `pq ingest --skip-prices` first."
        )

    if refresh_days is not None:
        cfg.ingest.edgar_refresh_days = refresh_days

    universe = pl.read_parquet(store.universe_path)
    n_eq = universe.filter(pl.col("asset_class") == "equity").height
    click.echo(
        f"Fetching SEC EDGAR XBRL companyfacts for {n_eq} equities "
        f"(cache refresh={cfg.ingest.edgar_refresh_days}d, rate<={cfg.ingest.edgar_rate_limit_rps} rps)..."
    )

    def _progress(done: int, total: int) -> None:
        click.echo(f"    Processed {done}/{total} companies...")

    pit_df = ingest_fundamentals(
        universe=universe,
        cfg=cfg.ingest,
        store=store,
        filing_lag_days=cfg.features.filing_lag_days,
        start_date=start_date,
        progress_cb=_progress,
    )
    n_syms = pit_df.select("symbol").n_unique()
    click.echo(
        f"Saved {pit_df.height:,} PIT filing snapshots across {n_syms} equities "
        f"({pit_df['filed_date'].min()} to {pit_df['filed_date'].max()}) -> {store.pit_fundamentals_path}"
    )


@cli.command()
@click.option("--start", "start_date", type=str, default=None, help="Override start date (YYYY-MM-DD).")
@click.option("--end", "end_date", type=str, default=None, help="Optional end date (YYYY-MM-DD).")
@click.option(
    "--symbols",
    "symbols_csv",
    type=str,
    default=None,
    help="Optional comma-separated subset of symbols to backfill & merge into daily_prices.parquet.",
)
@click.option(
    "--skip-membership",
    is_flag=True,
    default=False,
    help="Skip PIT S&P 500 membership seed ingestion.",
)
@click.option(
    "--skip-prices",
    is_flag=True,
    default=False,
    help="Skip downloading daily prices.",
)
@click.option(
    "--skip-fundamentals",
    is_flag=True,
    default=False,
    help="Skip SEC EDGAR fundamentals ingestion.",
)
@click.option(
    "--replace-prices",
    is_flag=True,
    default=False,
    help="Replace daily_prices.parquet instead of safe-merging with existing history.",
)
@click.option(
    "--allow-partial",
    is_flag=True,
    default=False,
    help="Bypass coverage guard when provider returns partial symbols (e.g. historical delistings).",
)
@click.pass_context
@lakehouse_writer
def ingest(
    ctx: click.Context,
    start_date: str | None,
    end_date: str | None,
    symbols_csv: str | None,
    skip_membership: bool,
    skip_prices: bool,
    skip_fundamentals: bool,
    replace_prices: bool,
    allow_partial: bool,
) -> None:
    """Ingest PIT membership, security master, daily prices (safe-merged), FRED rates, and SEC fundamentals."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    pit_mem: pl.DataFrame | None = None
    if skip_membership:
        click.echo("1/5 Skipping PIT S&P 500 membership seed (--skip-membership).")
        if store.pit_membership_path.exists():
            pit_mem = pl.read_parquet(store.pit_membership_path)
    else:
        click.echo("1/5 Ingesting versioned PIT S&P 500 membership seed & dated ticker aliases...")
        pit_mem, meta = ingest_pit_membership(cfg.ingest, store)
        click.echo(
            f"    Saved {pit_mem.height:,} intervals ({meta['coverage_start']} to {meta['coverage_end']}, "
            f"sha256={meta['source_sha256'][:12]}...) -> {store.pit_membership_path}"
        )

    click.echo("2/5 Building universe & security_master (S&P 500 current + historical + ETFs + watchlist)...")
    universe = build_universe(
        cfg.universe,
        store,
        pit_membership=pit_mem if cfg.ingest.include_historical_sp500_prices else None,
        historical_start_date=cfg.ingest.start_date,
        include_historical=cfg.ingest.include_historical_sp500_prices,
    )
    counts = universe.group_by("asset_class").len().sort("asset_class").iter_rows(named=True)
    summary = ", ".join(f"{r['asset_class']}={r['len']}" for r in counts)
    click.echo(
        f"    Saved {universe.height} symbols -> {store.universe_path} & {store.security_master_path} ({summary})"
    )

    click.echo(f"3/5 Fetching FRED risk-free series ({cfg.ingest.fred_rf_series})...")
    rf_df = ingest_risk_free(cfg.ingest, store, start_date=start_date)
    click.echo(
        f"    Saved {rf_df.height} daily rates "
        f"({rf_df['date'].min()} to {rf_df['date'].max()}) -> {store.risk_free_path}"
    )

    if skip_prices:
        click.echo("4/5 Skipping daily price download (--skip-prices).")
    else:
        sec_id_map = {
            str(r["symbol"]): str(r["security_id"])
            for r in universe.select(["symbol", "security_id"]).iter_rows(named=True)
        }
        if symbols_csv:
            symbols = [s.strip().upper() for s in symbols_csv.split(",") if s.strip()]
            if replace_prices:
                raise click.ClickException("--replace-prices requires a full-universe refresh.")
            required_symbols = symbols
        else:
            symbols = [symbol for symbol in universe["symbol"] if "@" not in symbol]
            required_symbols = universe.filter(
                pl.col("is_sp500_current") | (pl.col("asset_class") != "equity")
            )["symbol"].to_list()
            if not required_symbols:
                required_symbols = symbols

        click.echo(
            f"4/5 Downloading daily prices + corporate actions for {len(symbols)} symbols "
            f"from {start_date or cfg.ingest.start_date} via yfinance..."
        )

        def _price_progress(done: int, total: int) -> None:
            click.echo(f"    Downloaded {done}/{total} symbols...")

        try:
            prices, p_sum = ingest_prices(
                symbols=symbols,
                cfg=cfg.ingest,
                store=store,
                start_date=start_date,
                end_date=end_date,
                progress_cb=_price_progress,
                replace_existing=replace_prices,
                allow_partial=allow_partial,
                required_symbols=required_symbols,
                benchmark_symbols=[s for s in ("SPY", cfg.universe.cash_etf) if s in symbols],
                sec_id_map=sec_id_map,
            )
        except PartialRefreshError as exc:
            raise click.ClickException(str(exc)) from exc

        click.echo(
            f"    Saved {p_sum.total_rows:,} rows across {p_sum.total_symbols_in_store} symbols "
            f"(fetched={p_sum.fetched_symbols}/{p_sum.requested_symbols}, "
            f"retried_recovered={p_sum.retried_recovered_symbols}, "
            f"preserved_existing={p_sum.preserved_from_existing_symbols}, "
            f"missing={len(p_sum.missing_symbols)}) -> {store.daily_prices_path}"
        )

    if skip_fundamentals:
        click.echo("5/5 Skipping SEC EDGAR fundamentals (--skip-fundamentals).")
    else:
        click.echo("5/5 Ingesting SEC EDGAR point-in-time fundamentals...")
        ctx.invoke(ingest_fundamentals_cmd, start_date=start_date, refresh_days=None)


@cli.command("build-features")
@click.pass_context
@lakehouse_writer
def build_features_cmd(ctx: click.Context) -> None:
    """Compute point-in-time momentum, volatility, trend, SEC quality, and cross-sectional ranks."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    click.echo("Computing point-in-time features & cross-sectional ranks...")
    features = build_features(cfg.features, store)
    latest_date = features["date"].max()
    latest = features.filter((pl.col("date") == latest_date) & pl.col("is_eligible"))
    n_fund = latest.filter(pl.col("op_profitability").is_not_null()).height
    click.echo(
        f"Saved {features.height:,} feature rows -> {store.features_path} "
        f"(latest date: {latest_date}, eligible: {latest.height}, with PIT fundamentals: {n_fund})"
    )


@cli.command()
@click.option(
    "--as-of",
    "as_of_str",
    type=str,
    default=None,
    help="Signal evaluation date (YYYY-MM-DD). Defaults to latest available date.",
)
@click.option(
    "--use-ml/--no-use-ml",
    default=None,
    help="Score S&P 500 equities with purged walk-forward ML (defaults to config ml.enabled).",
)
@click.option(
    "--print-report/--no-print-report",
    default=True,
    show_default=True,
    help="Print the rendered Markdown signal memo to stdout.",
)
@click.pass_context
def signal(
    ctx: click.Context,
    as_of_str: str | None,
    use_ml: bool | None,
    print_report: bool,
) -> None:
    """Generate Buy / Sell ideas for individual S&P 500 stocks and Index/Sector ETFs."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    tables, manifest = _read_research_inputs(store)
    features = _compute_research_features(cfg, tables, manifest)
    risk_free = tables.get("risk_free")
    as_of = date.fromisoformat(as_of_str) if as_of_str else None

    if cfg.features.membership_mode == "pit":
        membership = tables["pit_sp500_membership"]
        coverage_start = membership["coverage_start"].min()
        coverage_end = membership["coverage_end"].max()
        if as_of is not None and not coverage_start <= as_of <= coverage_end:
            raise click.ClickException(f"Signal date outside membership coverage ({coverage_start} to {coverage_end}).")
        features = features.filter(pl.col("date").is_between(coverage_start, coverage_end))

    ml_active = cfg.ml.enabled if use_ml is None else use_ml
    manifest["use_ml"] = ml_active
    if ml_active:
        prices = tables["daily_prices"]
        resolved_as_of = _resolve_as_of_date(features, as_of)
        prior_d = _resolve_prior_month_date(features, resolved_as_of)
        targets = [d for d in (prior_d, resolved_as_of) if d is not None]
        click.echo(
            f"Scoring equities with purged walk-forward ML ({cfg.ml.model_type.upper()}) "
            f"as of {resolved_as_of}..."
        )
        features, _ = score_dates_with_ml(
            features, prices, cfg, target_dates=targets, corporate_exits=tables.get("corporate_exits")
        )

    if ml_active or cfg.features.membership_mode == "pit":
        LakehouseStore.record_run_features(manifest, features, key="evaluated_features")
    report_data = generate_signals(features=features, cfg=cfg, risk_free=risk_free, as_of=as_of)
    run_dir = save_signal_artifacts(report_data, cfg, store, manifest)

    if print_report:
        click.echo(render_signal_markdown(report_data, cash_etf=cfg.universe.cash_etf))
    click.echo(f"Saved signal artifacts -> {run_dir}")


def _read_research_inputs(store: LakehouseStore) -> tuple[dict, dict]:
    try:
        return store.read_research_inputs()
    except FileNotFoundError as exc:
        raise click.ClickException(f"Missing curated input {exc.filename}. Run pq ingest first.") from exc


def _compute_research_features(cfg, tables: dict, manifest: dict) -> pl.DataFrame:
    pit_mem = tables.get("pit_sp500_membership")
    if cfg.features.membership_mode == "pit" and (pit_mem is None or pit_mem.is_empty()):
        raise click.ClickException("Run pq ingest-membership before using historical S&P 500 membership.")
    features = compute_features(
        prices=tables["daily_prices"],
        universe=tables["universe"],
        cfg=cfg.features,
        pit_fundamentals=tables.get("pit_fundamentals"),
        pit_membership=pit_mem,
    )
    LakehouseStore.record_run_features(manifest, features)
    return features


@cli.command("ml-backtest")
@click.option(
    "--model",
    "model_type",
    type=click.Choice(["ridge", "hgb"]),
    default=None,
    help="Override ML model type (ridge or hgb).",
)
@click.option(
    "--print-report/--no-print-report",
    default=True,
    show_default=True,
    help="Print the rendered ML walk-forward tearsheet to stdout.",
)
@click.pass_context
def ml_backtest(ctx: click.Context, model_type: str | None, print_report: bool) -> None:
    """Run purged walk-forward ML cross-sectional ranker with OOS & holdout validation."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    if model_type is not None:
        cfg.ml.model_type = model_type

    tables, manifest = _read_research_inputs(store)
    prices = tables["daily_prices"]
    risk_free = tables.get("risk_free")
    pit_mem = tables.get("pit_sp500_membership")
    corp_exits = tables.get("corporate_exits")
    features = _compute_research_features(cfg, tables, manifest)

    click.echo(
        f"Running purged walk-forward ML ({cfg.ml.model_type.upper()}, "
        f"min_train={cfg.ml.min_train_months}m, features={len(cfg.ml.feature_columns)})..."
    )
    ml_res = run_walkforward_ml(
        features=features,
        prices=prices,
        cfg=cfg,
        risk_free=risk_free,
        pit_membership=pit_mem,
        corporate_exits=corp_exits,
    )
    LakehouseStore.record_run_features(manifest, ml_res.scored_features, key="evaluated_features")
    run_dir = save_ml_artifacts(ml_res, cfg, store, manifest)

    if print_report:
        click.echo(render_ml_markdown(ml_res, cfg))
    click.echo(f"Saved ML walk-forward artifacts -> {run_dir}")


@cli.command()
@click.option("--start", "start_date", type=str, default=None, help="Override backtest start date (YYYY-MM-DD).")
@click.option("--end", "end_date", type=str, default=None, help="Override backtest end date (YYYY-MM-DD).")
@click.option(
    "--print-report/--no-print-report",
    default=True,
    show_default=True,
    help="Print the rendered Markdown backtest tearsheet to stdout.",
)
@click.pass_context
def backtest(
    ctx: click.Context,
    start_date: str | None,
    end_date: str | None,
    print_report: bool,
) -> None:
    """Run monthly walk-forward backtest, Rank IC, quintiles, attribution, and coverage audit."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    if start_date is not None:
        cfg.backtest.start_date = start_date
    if end_date is not None:
        cfg.backtest.end_date = end_date

    tables, manifest = _read_research_inputs(store)
    prices = tables["daily_prices"]
    risk_free = tables.get("risk_free")
    pit_mem = tables.get("pit_sp500_membership")
    corp_exits = tables.get("corporate_exits")
    features = _compute_research_features(cfg, tables, manifest)

    result = run_backtest(
        features=features,
        prices=prices,
        cfg=cfg,
        risk_free=risk_free,
        pit_membership=pit_mem,
        corporate_exits=corp_exits,
    )
    run_dir = save_backtest_artifacts(result, cfg, store, manifest)

    if print_report:
        click.echo(render_backtest_markdown(result, cfg))
    click.echo(f"Saved backtest artifacts -> {run_dir}")


@cli.command()
@click.argument("config_paths", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--start",
    "start_date",
    type=str,
    default=None,
    help="Common backtest start date (YYYY-MM-DD) for apples-to-apples comparison.",
)
@click.option(
    "--end",
    "end_date",
    type=str,
    default=None,
    help="Common backtest end date (YYYY-MM-DD) — defaults to PIT seed coverage_end when comparing PIT.",
)
@click.pass_context
def compare(
    ctx: click.Context,
    config_paths: tuple[Path, ...],
    start_date: str | None,
    end_date: str | None,
) -> None:
    """Compare two or more rules/ML/membership configs side-by-side on identical dates."""
    if len(config_paths) < 2:
        raise click.ClickException("Provide at least two config paths to compare.")

    store: LakehouseStore = ctx.obj["store"]
    if not store.daily_prices_path.exists() or not store.universe_path.exists():
        raise click.ClickException("Missing curated Parquet data. Run `pq ingest` first.")

    prices = pl.read_parquet(store.daily_prices_path)
    universe = pl.read_parquet(store.universe_path)
    risk_free = pl.read_parquet(store.risk_free_path) if store.risk_free_path.exists() else None
    pit_fund = (
        pl.read_parquet(store.pit_fundamentals_path)
        if store.pit_fundamentals_path.exists()
        else None
    )
    pit_mem = (
        pl.read_parquet(store.pit_membership_path) if store.pit_membership_path.exists() else None
    )
    corp_exits = (
        pl.read_parquet(store.corporate_exits_path) if store.corporate_exits_path.exists() else None
    )

    loaded = [(p.stem, load_config(p)) for p in config_paths]
    any_pit = any(c.features.membership_mode == "pit" for _, c in loaded)

    end_limits = [date.fromisoformat(end_date)] if end_date else [
        date.fromisoformat(c.backtest.end_date) for _, c in loaded if c.backtest.end_date
    ]
    if any_pit:
        if pit_mem is None or pit_mem.is_empty():
            raise click.ClickException("Run pq ingest-membership before comparing historical membership.")
        end_limits.append(pit_mem["coverage_end"].max())
    common_end = min(end_limits).isoformat() if end_limits else None

    prepared: list[tuple[str, object, pl.DataFrame]] = []
    inferred_starts: list[str] = []
    for name, c in loaded:
        c_run = c.model_copy(deep=True)
        if common_end is not None:
            c_run.backtest.end_date = common_end
        feats = compute_features(
            prices,
            universe,
            c_run.features,
            pit_fundamentals=pit_fund,
            pit_membership=pit_mem,
        )
        if c_run.ml.enabled:
            ml_res = run_walkforward_ml(
                feats,
                prices,
                c_run,
                risk_free=risk_free,
                pit_membership=pit_mem,
                corporate_exits=corp_exits,
            )
            feats = ml_res.scored_features
            inferred_starts.append(ml_res.oos_start_date.isoformat())
        else:
            inferred_starts.append(c_run.backtest.start_date)
        prepared.append((name, c_run, feats))

    common_start = start_date or max(inferred_starts)
    for (_, c, _), inferred_start in zip(prepared, inferred_starts, strict=True):
        if c.ml.enabled:
            common_start = max(common_start, inferred_start)
    if any_pit:
        common_start = max(common_start, pit_mem["coverage_start"].min().isoformat())


    results = []
    for name, c, feats in prepared:
        c_eval = c.model_copy(deep=True)
        c_eval.backtest.start_date = common_start
        c_eval.backtest.end_date = common_end
        res = run_backtest(
            feats,
            prices,
            c_eval,
            risk_free=risk_free,
            pit_membership=pit_mem,
            corporate_exits=corp_exits,
        )
        results.append((name, res))

    first_res = results[0][1]
    click.echo(
        f"\n# Side-by-Side Strategy Comparison (`{first_res.start_date}` to `{first_res.end_date}`)\n"
    )
    click.echo(
        "| Config | Mode | CAGR | Ann. Vol | Sharpe | Beta | Max DD | Turnover "
        "| Rank IC | Buy - EW Mem | Buy - EW Elig | Buy - SPY | Cov % | Unres. Exits |"
    )
    click.echo(
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for name, res in results:
        b = res.metrics["stock_buy_ideas"]
        ew_m = res.metrics["ew_sp500_members"]
        ew_e = res.metrics["ew_eligible"]
        spy_m = res.metrics["spy"]
        ic = res.ic_stats
        aud = res.audit
        cov_s = f"{aud.avg_member_price_coverage_pct:.1f}%" if aud.avg_member_price_coverage_pct else "-"
        click.echo(
            f"| **{name}** | `{aud.membership_mode}` | {b.cagr * 100:+.1f}% | "
            f"{b.annual_vol * 100:.1f}% | {b.sharpe_vs_rf:.2f} | {res.attribution.beta_vs_spy:.2f} | "
            f"{b.max_drawdown * 100:+.1f}% | {b.annual_turnover * 100:.1f}% | "
            f"{ic.mean_ic:+.4f} | {(b.cagr - ew_m.cagr) * 100:+.1f}% | "
            f"{(b.cagr - ew_e.cagr) * 100:+.1f}% | {(b.cagr - spy_m.cagr) * 100:+.1f}% | "
            f"{cov_s} | {aud.unresolved_exits_count} |"
        )
    spy_b = first_res.metrics["spy"]
    click.echo(
        f"| _SPY (Cap-Weight)_ | `etf` | {spy_b.cagr * 100:+.1f}% | {spy_b.annual_vol * 100:.1f}% | "
        f"{spy_b.sharpe_vs_rf:.2f} | 1.00 | {spy_b.max_drawdown * 100:+.1f}% | "
        f"{spy_b.annual_turnover * 100:.1f}% | - | - | - | +0.0% | - | 0 |"
    )


@cli.command("run-all")
@click.option("--start", "start_date", type=str, default=None, help="Override ingest start date.")
@click.pass_context
def run_all(ctx: click.Context, start_date: str | None) -> None:
    """Run full pipeline: ingest -> build-features -> backtest -> signal."""
    ctx.invoke(
        ingest,
        start_date=start_date,
        end_date=None,
        symbols_csv=None,
        skip_membership=False,
        skip_prices=False,
        skip_fundamentals=False,
        replace_prices=False,
        allow_partial=False,
    )
    ctx.invoke(build_features_cmd)
    ctx.invoke(backtest, start_date=None, end_date=None, print_report=True)
    ctx.invoke(signal, as_of_str=None, use_ml=None, print_report=True)


@cli.command()
@click.option(
    "--tickers",
    type=str,
    default=None,
    help="Optional comma-separated extra tickers to force-include in Stage 2 enrichment (e.g. NVDA,TSM).",
)
@click.option(
    "--top",
    "top_n",
    type=int,
    default=10,
    show_default=True,
    help="Number of top candidates to show per playbook.",
)
@click.option(
    "--shortlist",
    "shortlist_per_bucket",
    type=int,
    default=12,
    show_default=True,
    help="Stage-1 shortlist size per playbook before Stage-2 options/estimates enrichment.",
)
@click.option(
    "--print-report/--no-print-report",
    default=True,
    show_default=True,
    help="Print the rendered Markdown live report to stdout.",
)
@click.pass_context
def live(
    ctx: click.Context,
    tickers: str | None,
    top_n: int,
    shortlist_per_bucket: int,
    print_report: bool,
) -> None:
    """On-demand live crash/event scan (intraday VWAP/RVOL, options flow/IV, estimates, SEC quality)."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    features = pl.read_parquet(store.features_path) if store.features_path.exists() else None
    universe = pl.read_parquet(store.universe_path) if store.universe_path.exists() else None
    if features is None and universe is None:
        raise click.ClickException(
            "Missing local universe/features. Run `pq ingest` and `pq build-features` first."
        )

    extra_list = [t.strip() for t in tickers.split(",") if t.strip()] if tickers else None
    click.echo(
        "Running on-demand 2-stage live scan "
        "(Stage 1: S&P 500 + VIX/Credit/Sectors -> Stage 2: Intraday/Options/Estimates)..."
    )
    res = run_live_scan(
        cfg=cfg,
        features=features,
        universe=universe,
        extra_tickers=extra_list,
        shortlist_per_bucket=shortlist_per_bucket,
        top_n=top_n,
    )
    run_dir = save_live_scan_artifacts(res, cfg, store)
    if print_report:
        click.echo(render_live_scan_markdown(res, cash_etf=cfg.universe.cash_etf))
    click.echo(f"Saved live tactical snapshot -> {run_dir}")


@cli.command()
@click.option(
    "--skip-insiders",
    is_flag=True,
    default=False,
    help="Skip SEC Form 4 insider lookup for faster turnaround.",
)
@click.option(
    "--print-report/--no-print-report",
    default=True,
    show_default=True,
    help="Print the rendered Markdown watchlist report to stdout.",
)
@click.pass_context
def watchlist(ctx: click.Context, skip_insiders: bool, print_report: bool) -> None:
    """Instant on-demand tactical report across your personal watchlist & held positions."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    features = pl.read_parquet(store.features_path) if store.features_path.exists() else None
    universe = pl.read_parquet(store.universe_path) if store.universe_path.exists() else None

    n_wl = len(set(cfg.universe.watchlist) | set(cfg.universe.positions))
    click.echo(
        f"Running live tactical scan across {n_wl} watchlist & position tickers "
        "(intraday VWAP/RVOL, options flow/IV, analyst estimates, SEC quality & Form 4 insiders)..."
    )
    res = scan_watchlist(
        cfg=cfg,
        features=features,
        universe=universe,
        include_insiders=not skip_insiders,
    )
    run_dir = save_watchlist_artifacts(res, cfg, store)
    if print_report:
        click.echo(render_watchlist_markdown(res, cash_etf=cfg.universe.cash_etf))
    click.echo(f"Saved watchlist snapshot -> {run_dir}")


@cli.command()
@click.argument("tickers", nargs=-1, required=True, type=str)
@click.option(
    "--skip-insiders",
    is_flag=True,
    default=False,
    help="Skip SEC Form 4 insider lookup.",
)
@click.option(
    "--print-report/--no-print-report",
    default=True,
    show_default=True,
    help="Print the rendered Markdown ticker dossier to stdout.",
)
@click.pass_context
def analyze(
    ctx: click.Context,
    tickers: tuple[str, ...],
    skip_insiders: bool,
    print_report: bool,
) -> None:
    """Instant on-demand deep-dive dossier for any ticker(s) (e.g. `pq analyze NVDA AMD SPY`)."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    features = pl.read_parquet(store.features_path) if store.features_path.exists() else None
    universe = pl.read_parquet(store.universe_path) if store.universe_path.exists() else None

    click.echo(
        f"Fetching live intraday, options flow, estimates & insiders for {', '.join(tickers)}..."
    )
    res = analyze_tickers(
        tickers=list(tickers),
        cfg=cfg,
        features=features,
        universe=universe,
        include_insiders=not skip_insiders,
    )
    run_dir = save_ticker_analysis_artifacts(res, cfg, store)
    if print_report:
        click.echo(render_ticker_analysis_markdown(res, cash_etf=cfg.universe.cash_etf))
    click.echo(f"Saved ticker dossier -> {run_dir}")


@cli.command()
@click.argument("tickers", nargs=-1)
@click.option("--port", type=click.IntRange(1024, 65535), default=8765, show_default=True)
@click.pass_context
def dashboard(ctx: click.Context, tickers: tuple[str, ...], port: int) -> None:
    """Open the decision dashboard for the configured watchlist or supplied TICKERS."""
    from quant_platform.dashboard.core import DEFAULT_SYMBOLS, MAX_SYMBOLS, SYMBOL_RE, Dashboard
    from quant_platform.dashboard.server import dashboard_server
    from quant_platform.ingest.universe import normalize_yahoo_symbol

    cfg = ctx.obj["cfg"]
    requested = tickers or cfg.universe.watchlist or DEFAULT_SYMBOLS
    if any(not SYMBOL_RE.fullmatch(ticker.strip().upper()) for ticker in requested):
        raise click.ClickException("Provide valid ticker symbols.")
    symbols = tuple(dict.fromkeys(normalize_yahoo_symbol(ticker) for ticker in requested))
    if len(symbols) > MAX_SYMBOLS:
        raise click.ClickException(f"Provide up to {MAX_SYMBOLS} distinct symbols.")
    try:
        server = dashboard_server(Dashboard(cfg, ctx.obj["store"], symbols), port)
    except OSError as exc:
        raise click.ClickException(f"Could not start the dashboard on port {port}. {exc}") from exc
    with server:
        click.echo(f"Paper research dashboard → http://127.0.0.1:{port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


@cli.command()
@click.argument("sql", type=str)
@click.option("--limit", type=int, default=50, show_default=True, help="Max rows to display.")
@click.pass_context
def query(ctx: click.Context, sql: str, limit: int) -> None:
    """Run ad-hoc DuckDB SQL against curated & feature Parquet views."""
    store: LakehouseStore = ctx.obj["store"]
    df = store.query_sql(sql)
    with pl.Config(tbl_rows=limit, tbl_cols=20, tbl_width_chars=140):
        click.echo(df)
