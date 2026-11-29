"""Click CLI (`pq`) for the Personal Quant Platform."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import click
import polars as pl

from quant_platform.backtest.engine import run_backtest
from quant_platform.config import DEFAULT_CONFIG_PATH, load_config
from quant_platform.features.momentum import build_features, compute_features
from quant_platform.ingest.fundamentals import ingest_fundamentals
from quant_platform.ingest.prices import ingest_prices
from quant_platform.ingest.risk_free import ingest_risk_free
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
from quant_platform.storage import LakehouseStore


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


@cli.command("ingest-fundamentals")
@click.option("--start", "start_date", type=str, default=None, help="Override start date (YYYY-MM-DD).")
@click.option(
    "--refresh-days",
    type=int,
    default=None,
    help="Re-download raw SEC JSON if older than N days (0 forces full refresh).",
)
@click.pass_context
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
@click.pass_context
def ingest(
    ctx: click.Context,
    start_date: str | None,
    end_date: str | None,
    skip_prices: bool,
    skip_fundamentals: bool,
) -> None:
    """Ingest S&P 500 universe, Index/Sector ETFs, SGOV, daily prices, FRED rates, and SEC fundamentals."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    click.echo("1/4 Building universe (S&P 500 + Index/Sector ETFs + SGOV + custom tickers)...")
    universe = build_universe(cfg.universe, store)
    counts = universe.group_by("asset_class").len().sort("asset_class").iter_rows(named=True)
    summary = ", ".join(f"{r['asset_class']}={r['len']}" for r in counts)
    click.echo(f"    Saved {universe.height} symbols -> {store.universe_path} ({summary})")

    click.echo(f"2/4 Fetching FRED risk-free series ({cfg.ingest.fred_rf_series})...")
    rf_df = ingest_risk_free(cfg.ingest, store, start_date=start_date)
    click.echo(
        f"    Saved {rf_df.height} daily rates "
        f"({rf_df['date'].min()} to {rf_df['date'].max()}) -> {store.risk_free_path}"
    )

    if skip_prices:
        click.echo("3/4 Skipping daily price download (--skip-prices).")
    else:
        symbols = universe["symbol"].to_list()
        click.echo(
            f"3/4 Downloading daily prices for {len(symbols)} symbols "
            f"from {start_date or cfg.ingest.start_date} via yfinance..."
        )

        def _price_progress(done: int, total: int) -> None:
            click.echo(f"    Downloaded {done}/{total} symbols...")

        prices = ingest_prices(
            symbols=symbols,
            cfg=cfg.ingest,
            store=store,
            start_date=start_date,
            end_date=end_date,
            progress_cb=_price_progress,
        )
        n_syms = prices.select("symbol").n_unique()
        click.echo(
            f"    Saved {prices.height:,} price rows across {n_syms} symbols "
            f"({prices['date'].min()} to {prices['date'].max()}) -> {store.daily_prices_path}"
        )

    if skip_fundamentals:
        click.echo("4/4 Skipping SEC EDGAR fundamentals (--skip-fundamentals).")
    else:
        click.echo("4/4 Ingesting SEC EDGAR point-in-time fundamentals...")
        ctx.invoke(ingest_fundamentals_cmd, start_date=start_date, refresh_days=None)


@cli.command("build-features")
@click.pass_context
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

    if not store.features_path.exists():
        raise click.ClickException(
            f"Missing {store.features_path}. Run `pq ingest` and `pq build-features` first."
        )

    features = pl.read_parquet(store.features_path)
    risk_free = pl.read_parquet(store.risk_free_path) if store.risk_free_path.exists() else None
    as_of = date.fromisoformat(as_of_str) if as_of_str else None

    ml_active = cfg.ml.enabled if use_ml is None else use_ml
    if ml_active:
        if not store.daily_prices_path.exists():
            raise click.ClickException("Missing daily_prices.parquet required for ML training.")
        prices = pl.read_parquet(store.daily_prices_path)
        resolved_as_of = _resolve_as_of_date(features, as_of)
        prior_d = _resolve_prior_month_date(features, resolved_as_of)
        targets = [d for d in (prior_d, resolved_as_of) if d is not None]
        click.echo(
            f"Scoring equities with purged walk-forward ML ({cfg.ml.model_type.upper()}) "
            f"as of {resolved_as_of}..."
        )
        features, _ = score_dates_with_ml(features, prices, cfg, target_dates=targets)

    report_data = generate_signals(features=features, cfg=cfg, risk_free=risk_free, as_of=as_of)
    run_dir = save_signal_artifacts(report_data, cfg, store)

    if print_report:
        click.echo(render_signal_markdown(report_data, cash_etf=cfg.universe.cash_etf))
    click.echo(f"Saved signal artifacts -> {run_dir}")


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

    if not store.features_path.exists() or not store.daily_prices_path.exists():
        raise click.ClickException(
            "Missing curated prices or features. Run `pq ingest` and `pq build-features` first."
        )

    if model_type is not None:
        cfg.ml.model_type = model_type

    features = pl.read_parquet(store.features_path)
    prices = pl.read_parquet(store.daily_prices_path)
    risk_free = pl.read_parquet(store.risk_free_path) if store.risk_free_path.exists() else None

    click.echo(
        f"Running purged walk-forward ML ({cfg.ml.model_type.upper()}, "
        f"min_train={cfg.ml.min_train_months}m, features={len(cfg.ml.feature_columns)})..."
    )
    ml_res = run_walkforward_ml(features=features, prices=prices, cfg=cfg, risk_free=risk_free)
    run_dir = save_ml_artifacts(ml_res, cfg, store)

    if print_report:
        click.echo(render_ml_markdown(ml_res, cfg))
    click.echo(f"Saved ML walk-forward artifacts -> {run_dir}")


@cli.command()
@click.option("--start", "start_date", type=str, default=None, help="Override backtest start date (YYYY-MM-DD).")
@click.option(
    "--print-report/--no-print-report",
    default=True,
    show_default=True,
    help="Print the rendered Markdown backtest tearsheet to stdout.",
)
@click.pass_context
def backtest(ctx: click.Context, start_date: str | None, print_report: bool) -> None:
    """Run monthly walk-forward backtest, Rank IC, quintiles, and per-factor diagnostics."""
    cfg = ctx.obj["cfg"]
    store: LakehouseStore = ctx.obj["store"]

    if not store.features_path.exists() or not store.daily_prices_path.exists():
        raise click.ClickException(
            "Missing curated prices or features. Run `pq ingest` and `pq build-features` first."
        )

    if start_date is not None:
        cfg.backtest.start_date = start_date

    features = pl.read_parquet(store.features_path)
    prices = pl.read_parquet(store.daily_prices_path)
    risk_free = pl.read_parquet(store.risk_free_path) if store.risk_free_path.exists() else None

    result = run_backtest(features=features, prices=prices, cfg=cfg, risk_free=risk_free)
    run_dir = save_backtest_artifacts(result, cfg, store)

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
    help="Common backtest start date (YYYY-MM-DD) for apples-to-apples OOS comparison.",
)
@click.pass_context
def compare(ctx: click.Context, config_paths: tuple[Path, ...], start_date: str | None) -> None:
    """Compare two or more rules/ML configs side-by-side on the same curated Parquet tables."""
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

    loaded = [(p.stem, load_config(p)) for p in config_paths]

    # Pre-score any ML configs and determine common start date if any ML config is included
    prepared: list[tuple[str, object, pl.DataFrame]] = []
    inferred_starts: list[str] = []
    for name, c in loaded:
        feats = compute_features(prices, universe, c.features, pit_fundamentals=pit_fund)
        if c.ml.enabled:
            ml_res = run_walkforward_ml(feats, prices, c, risk_free=risk_free)
            feats = ml_res.scored_features
            inferred_starts.append(ml_res.oos_start_date.isoformat())
        else:
            inferred_starts.append(c.backtest.start_date)
        prepared.append((name, c, feats))

    common_start = start_date or max(inferred_starts)

    results = []
    for name, c, feats in prepared:
        c_eval = c.model_copy(deep=True)
        c_eval.backtest.start_date = common_start
        res = run_backtest(feats, prices, c_eval, risk_free=risk_free)
        results.append((name, res))

    first_res = results[0][1]
    click.echo(
        f"\n# Side-by-Side Strategy Comparison (`{first_res.start_date}` to `{first_res.end_date}`)\n"
    )
    click.echo(
        "| Config | CAGR | Ann. Vol | Sharpe (vs RF) | Max DD | Calmar "
        "| Ann. Turnover | Mean Rank IC | IC t-stat | Buy - EW Spread |"
    )
    click.echo("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, res in results:
        b = res.metrics["stock_buy_ideas"]
        ew = res.metrics["ew_sp500"]
        ic = res.ic_stats
        click.echo(
            f"| **{name}** | {b.cagr * 100:+.1f}% | {b.annual_vol * 100:.1f}% | "
            f"{b.sharpe_vs_rf:.2f} | {b.max_drawdown * 100:+.1f}% | {b.calmar:.2f} | "
            f"{b.annual_turnover * 100:.1f}% | {ic.mean_ic:+.4f} | {ic.ic_tstat:+.2f} | "
            f"{(b.cagr - ew.cagr) * 100:+.1f}% |"
        )
    ew_m = first_res.metrics["ew_sp500"]
    spy_m = first_res.metrics["spy"]
    click.echo(
        f"| _Equal-Weight S&P 500_ | {ew_m.cagr * 100:+.1f}% | {ew_m.annual_vol * 100:.1f}% | "
        f"{ew_m.sharpe_vs_rf:.2f} | {ew_m.max_drawdown * 100:+.1f}% | {ew_m.calmar:.2f} | "
        f"{ew_m.annual_turnover * 100:.1f}% | - | - | +0.0% |"
    )
    click.echo(
        f"| _SPY (Cap-Weight)_ | {spy_m.cagr * 100:+.1f}% | {spy_m.annual_vol * 100:.1f}% | "
        f"{spy_m.sharpe_vs_rf:.2f} | {spy_m.max_drawdown * 100:+.1f}% | {spy_m.calmar:.2f} | "
        f"{spy_m.annual_turnover * 100:.1f}% | - | - | {(spy_m.cagr - ew_m.cagr) * 100:+.1f}% |"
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
        skip_prices=False,
        skip_fundamentals=False,
    )
    ctx.invoke(build_features_cmd)
    ctx.invoke(backtest, start_date=None, print_report=True)
    ctx.invoke(signal, as_of_str=None, print_report=True)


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
@click.argument("sql", type=str)
@click.option("--limit", type=int, default=50, show_default=True, help="Max rows to display.")
@click.pass_context
def query(ctx: click.Context, sql: str, limit: int) -> None:
    """Run ad-hoc DuckDB SQL against curated & feature Parquet views."""
    store: LakehouseStore = ctx.obj["store"]
    df = store.query_sql(sql)
    with pl.Config(tbl_rows=limit, tbl_cols=20, tbl_width_chars=140):
        click.echo(df)
