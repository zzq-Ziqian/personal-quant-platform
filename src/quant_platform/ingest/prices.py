"""Daily OHLCV, corporate-action provenance, and safe merge price ingestion."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Protocol

import numpy as np
import pandas as pd
import polars as pl
import yfinance as yf

from quant_platform.config import IngestConfig
from quant_platform.ingest.membership import make_security_id
from quant_platform.storage import LakehouseStore

PRICE_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date,
    "symbol": pl.String,
    "security_id": pl.String,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "adj_close": pl.Float64,
    "as_traded_close_est": pl.Float64,
    "dividends": pl.Float64,
    "stock_splits": pl.Float64,
    "volume": pl.Int64,
    "price_basis": pl.String,
    "provider": pl.String,
    "ingested_at": pl.Datetime("us", "UTC"),
}


class PartialRefreshError(RuntimeError):
    """Raised when a provider refresh returns below minimum coverage and would corrupt history."""


@dataclass(frozen=True)
class PriceIngestSummary:
    requested_symbols: int
    fetched_symbols: int
    retried_recovered_symbols: int
    missing_symbols: list[str]
    preserved_from_existing_symbols: int
    total_rows: int
    total_symbols_in_store: int


class PriceProvider(Protocol):
    """Protocol for price data providers (swap yfinance for Alpaca/Tiingo/Norgate/Sharadar)."""

    name: str

    def fetch_daily_prices(
        self,
        symbols: list[str],
        start_date: str,
        end_date: str | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> pl.DataFrame: ...


def _reconstruct_as_traded_close(closes: np.ndarray, splits: np.ndarray) -> np.ndarray:
    """Reconstruct unadjusted as-traded close from Yahoo split-adjusted close & split events.

    Yahoo's `Close` divides historical pre-split prices by all subsequent split factors.
    Multiplying by the cumulative product of strictly future split ratios restores the
    approximate as-traded price on each historical date.
    """
    n = len(closes)
    if n == 0:
        return closes
    factors = np.where((splits > 0.0) & np.isfinite(splits), splits, 1.0)
    # Cumulative product of splits strictly AFTER index i
    future_cum = np.ones(n, dtype=np.float64)
    running = 1.0
    for i in range(n - 2, -1, -1):
        running *= factors[i + 1]
        future_cum[i] = running
    return closes * future_cum


def _extract_ticker_frame(
    raw_df: pd.DataFrame,
    symbol: str,
    multi_ticker: bool,
    ingested_at: datetime,
    provider_name: str,
    security_id: str | None = None,
) -> pl.DataFrame | None:
    """Normalize a single ticker slice from yfinance download output, preserving corporate actions."""
    if raw_df is None or raw_df.empty:
        return None

    if multi_ticker:
        if not isinstance(raw_df.columns, pd.MultiIndex):
            return None
        level0 = raw_df.columns.get_level_values(0)
        if symbol not in level0:
            return None
        sub = raw_df[symbol].copy()
    else:
        sub = raw_df.copy()
        if isinstance(sub.columns, pd.MultiIndex):
            level0 = sub.columns.get_level_values(0)
            if symbol in level0:
                sub = sub[symbol].copy()
            else:
                sub.columns = [c[0] for c in sub.columns]

    sub = sub.dropna(how="all")
    if sub.empty:
        return None

    col_lookup = {str(c).strip().lower(): c for c in sub.columns}
    close_col = col_lookup.get("close")
    adj_close_col = col_lookup.get("adj close")
    if close_col is None or adj_close_col is None:
        return None

    idx = pd.to_datetime(sub.index).tz_localize(None)
    closes = pd.to_numeric(sub[close_col], errors="coerce")
    adj_closes = pd.to_numeric(sub[adj_close_col], errors="coerce")
    divs = (
        pd.to_numeric(sub[col_lookup["dividends"]], errors="coerce").fillna(0.0)
        if "dividends" in col_lookup
        else pd.Series(0.0, index=sub.index)
    )
    splits = (
        pd.to_numeric(sub[col_lookup["stock splits"]], errors="coerce").fillna(0.0)
        if "stock splits" in col_lookup
        else pd.Series(0.0, index=sub.index)
    )

    normalized = pd.DataFrame(
        {
            "date": idx.date,
            "symbol": symbol,
            "open": pd.to_numeric(sub[col_lookup["open"]], errors="coerce")
            if "open" in col_lookup
            else None,
            "high": pd.to_numeric(sub[col_lookup["high"]], errors="coerce")
            if "high" in col_lookup
            else None,
            "low": pd.to_numeric(sub[col_lookup["low"]], errors="coerce")
            if "low" in col_lookup
            else None,
            "close": closes,
            "adj_close": adj_closes,
            "dividends": divs,
            "stock_splits": splits,
            "volume": pd.to_numeric(sub[col_lookup["volume"]], errors="coerce")
            .fillna(0)
            .round()
            .astype("int64")
            if "volume" in col_lookup
            else 0,
        }
    )
    normalized = normalized.dropna(subset=["close", "adj_close"])
    normalized = normalized[(normalized["close"] > 0) & (normalized["adj_close"] > 0)]
    if normalized.empty:
        return None

    normalized = normalized.sort_values("date")
    as_traded = _reconstruct_as_traded_close(
        normalized["close"].to_numpy(dtype=np.float64),
        normalized["stock_splits"].to_numpy(dtype=np.float64),
    )
    normalized["as_traded_close_est"] = as_traded

    sec_id = security_id or make_security_id("equity", symbol)
    df = pl.from_pandas(normalized)
    return (
        df.with_columns(
            pl.lit(sec_id).alias("security_id"),
            pl.lit("yahoo_split_adj_close|yahoo_total_return_adj_close").alias("price_basis"),
            pl.lit(provider_name).alias("provider"),
            pl.lit(ingested_at).alias("ingested_at"),
        )
        .select(list(PRICE_SCHEMA.keys()))
        .cast(PRICE_SCHEMA)
    )


class YFinanceProvider:
    """Free Yahoo Finance daily price provider with chunked downloads & missing-symbol retries."""

    name = "yfinance"

    def __init__(
        self,
        batch_size: int = 50,
        max_retries: int = 3,
        retry_missing_individually: bool = True,
        max_individual_retries: int = 40,
    ) -> None:
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_missing_individually = retry_missing_individually
        self.max_individual_retries = max_individual_retries
        self.last_retried_recovered = 0

    def fetch_daily_prices(
        self,
        symbols: list[str],
        start_date: str,
        end_date: str | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> pl.DataFrame:
        unique_symbols = sorted(set(symbols))
        if not unique_symbols:
            return pl.DataFrame(schema=PRICE_SCHEMA)

        ingested_at = datetime.now(UTC)
        chunks = [
            unique_symbols[i : i + self.batch_size]
            for i in range(0, len(unique_symbols), self.batch_size)
        ]
        frames: list[pl.DataFrame] = []
        fetched_set: set[str] = set()
        done = 0

        for batch in chunks:
            raw_df: pd.DataFrame | None = None
            for attempt in range(1, self.max_retries + 1):
                try:
                    raw_df = yf.download(
                        tickers=batch if len(batch) > 1 else batch[0],
                        start=start_date,
                        end=None,
                        auto_adjust=False,
                        actions=True,
                        group_by="ticker",
                        threads=True,
                        progress=False,
                    )
                    break
                except Exception:  # pragma: no cover - network retry path
                    time.sleep(1.5 * attempt)

            if raw_df is not None:
                multi = len(batch) > 1
                for sym in batch:
                    sym_df = _extract_ticker_frame(
                        raw_df=raw_df,
                        symbol=sym,
                        multi_ticker=multi,
                        ingested_at=ingested_at,
                        provider_name=self.name,
                    )
                    if sym_df is not None and not sym_df.is_empty():
                        frames.append(sym_df)
                        fetched_set.add(sym)

            done += len(batch)
            if progress_cb is not None:
                progress_cb(done, len(unique_symbols))

        # Individually retry transient batch drops (e.g. MAR, BF-B, CTAS) when missing count is bounded
        missing_after_batch = [s for s in unique_symbols if s not in fetched_set]
        self.last_retried_recovered = 0
        if (
            self.retry_missing_individually
            and 0 < len(missing_after_batch) <= self.max_individual_retries
        ):
            for sym in missing_after_batch:
                try:
                    single_df = yf.download(
                        tickers=sym,
                        start=start_date,
                        end=None,
                        auto_adjust=False,
                        actions=True,
                        group_by="ticker",
                        threads=False,
                        progress=False,
                    )
                    sym_df = _extract_ticker_frame(
                        raw_df=single_df,
                        symbol=sym,
                        multi_ticker=False,
                        ingested_at=ingested_at,
                        provider_name=self.name,
                    )
                    if sym_df is not None and not sym_df.is_empty():
                        frames.append(sym_df)
                        fetched_set.add(sym)
                        self.last_retried_recovered += 1
                except Exception:  # pragma: no cover
                    continue

        if not frames:
            return pl.DataFrame(schema=PRICE_SCHEMA)

        prices = pl.concat(frames, how="vertical")
        if end_date is not None:
            # Yahoo's historical closes reflect later splits. Reconstruct before slicing.
            prices = prices.filter(pl.col("date") < date.fromisoformat(end_date))
        return (
            prices
            .unique(subset=["symbol", "date"], keep="last")
            .sort(["symbol", "date"])
        )


def _upgrade_legacy_price_schema(df: pl.DataFrame) -> pl.DataFrame:
    """Upgrade pre-foundation daily_prices.parquet cleanly to PRICE_SCHEMA."""
    out = df
    if "security_id" not in out.columns:
        out = out.with_columns(
            pl.col("symbol")
            .map_elements(lambda s: make_security_id("equity", str(s)), return_dtype=pl.String)
            .alias("security_id")
        )
    if "as_traded_close_est" not in out.columns:
        out = out.with_columns(pl.col("close").alias("as_traded_close_est"))
    if "dividends" not in out.columns:
        out = out.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("dividends"))
    if "stock_splits" not in out.columns:
        out = out.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("stock_splits"))
    if "price_basis" not in out.columns:
        out = out.with_columns(
            pl.lit("yahoo_split_adj_close|yahoo_total_return_adj_close").alias("price_basis")
        )
    return out.select(list(PRICE_SCHEMA.keys())).cast(PRICE_SCHEMA)


def _attach_security_ids(
    prices: pl.DataFrame,
    sec_id_map: dict[str, str] | None,
) -> pl.DataFrame:
    if not sec_id_map or prices.is_empty():
        return prices
    map_df = pl.DataFrame(
        {"symbol": list(sec_id_map.keys()), "_mapped_sid": list(sec_id_map.values())}
    )
    return (
        prices.join(map_df, on="symbol", how="left")
        .with_columns(pl.coalesce([pl.col("_mapped_sid"), pl.col("security_id")]).alias("security_id"))
        .drop("_mapped_sid")
    )


def _symbols_with_unsafe_price_splices(existing: pl.DataFrame, fetched: pl.DataFrame) -> set[str]:
    """Identify partial series with an unverified or changed adjustment basis."""
    key = ["symbol", "date"]
    retained = existing.join(fetched.select(key), on=key, how="anti")
    partial = set(retained["symbol"]) & set(fetched["symbol"])
    if not partial:
        return set()
    basis_columns = ["adj_close", "close", "as_traded_close_est", "price_basis", "provider"]
    overlap = existing.select(key + basis_columns).join(
        fetched.select(key + basis_columns), on=key, suffix="_new"
    )
    changed = overlap.filter(
        (pl.col("provider") != pl.col("provider_new"))
        | (pl.col("price_basis") != pl.col("price_basis_new"))
        | ((pl.col("adj_close") / pl.col("adj_close_new") - 1).abs() > 1e-5)
        | ((pl.col("close") / pl.col("close_new") - 1).abs() > 1e-5)
        | ((pl.col("as_traded_close_est") / pl.col("as_traded_close_est_new") - 1).abs() > 1e-5)
    )
    return partial & ((partial - set(overlap["symbol"])) | set(changed["symbol"]))


def ingest_prices(
    symbols: list[str],
    cfg: IngestConfig,
    store: LakehouseStore,
    provider: PriceProvider | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    replace_existing: bool = False,
    allow_partial: bool = False,
    required_symbols: list[str] | None = None,
    benchmark_symbols: list[str] | None = None,
    sec_id_map: dict[str, str] | None = None,
    through_session: date | None = None,
    recheck_cb: Callable[[int], None] | None = None,
) -> tuple[pl.DataFrame, PriceIngestSummary]:
    """Fetch and safely merge prices. A completed session selects incremental refresh mode."""
    unique_req = sorted(set(symbols))
    if through_session is not None and (start_date or end_date or replace_existing):
        raise ValueError("An incremental refresh uses the configured start and preserves existing history.")
    active_provider = provider or YFinanceProvider(
        batch_size=cfg.batch_size,
        max_retries=cfg.max_retries,
    )
    existing = None
    if not replace_existing and store.daily_prices_path.exists():
        existing = _upgrade_legacy_price_schema(pl.read_parquet(store.daily_prices_path))
    if through_session is None:
        fetched = active_provider.fetch_daily_prices(
            symbols=unique_req,
            start_date=start_date or cfg.start_date,
            end_date=end_date,
            progress_cb=progress_cb,
        )
    else:
        # Batch symbols by how far behind they are. New symbols need their first backfill.
        history_start = date.fromisoformat(cfg.start_date)
        start_by_symbol = {}
        if existing is not None:
            latest = (
                existing.filter((pl.col("date") <= through_session) & pl.col("symbol").is_in(unique_req))
                .group_by("symbol")
                .agg(pl.col("date").max())
            )
            start_by_symbol = {
                symbol: max(history_start, latest_session - timedelta(days=14))
                for symbol, latest_session in latest.iter_rows()
            }
        groups: dict[date, list[str]] = {}
        for symbol in unique_req:
            groups.setdefault(start_by_symbol.get(symbol, history_start), []).append(symbol)
        frames = []
        done = 0
        until = (through_session + timedelta(days=1)).isoformat()

        def report_group_progress(completed: int, _: int) -> None:
            if progress_cb:
                progress_cb(done + completed, len(unique_req))

        for start, group in sorted(groups.items(), reverse=True):
            if start <= through_session:
                frame = active_provider.fetch_daily_prices(
                    group, start.isoformat(), end_date=until,
                    progress_cb=report_group_progress if progress_cb else None,
                )
                if not frame.is_empty():
                    frames.append(
                        frame.filter(pl.col("symbol").is_in(group) & pl.col("date").is_between(start, through_session))
                    )
            done += len(group)
            if progress_cb:
                progress_cb(done, len(unique_req))
        fetched = pl.concat(frames) if frames else pl.DataFrame(schema=PRICE_SCHEMA)
    if not fetched.is_empty():
        fetched = fetched.filter(pl.col("symbol").is_in(unique_req))
    if fetched.is_empty():
        raise PartialRefreshError("Price ingestion returned 0 rows; existing history preserved.")

    fetched = _attach_security_ids(_upgrade_legacy_price_schema(fetched), sec_id_map)
    fetched_syms = set(fetched["symbol"].unique().to_list())
    missing_syms = sorted(set(unique_req) - fetched_syms)
    required = set(unique_req if required_symbols is None else required_symbols)
    provider_coverage = required & fetched_syms
    available = provider_coverage
    minimum_coverage = 1.0 if replace_existing else cfg.min_symbol_coverage_ratio

    if through_session is None:
        missing_benchmarks = set(benchmark_symbols or []) - fetched_syms
    else:
        if not allow_partial and required and len(provider_coverage) / len(required) < minimum_coverage:
            raise PartialRefreshError(
                f"Provider returned bars for only {len(provider_coverage)}/{len(required)} required symbols. "
                f"Existing prices were left untouched. Sample missing: {sorted(required - fetched_syms)[:15]}"
            )
        candidates = fetched if existing is None else pl.concat([existing, fetched])
        recent = (
            candidates.filter(pl.col("date") == through_session)
            .unique(subset=["symbol"], keep="last")
            .filter(pl.col("volume") > 0)
        )
        recent_symbols = set(recent["symbol"])
        missing_benchmarks = set(benchmark_symbols or []) - (recent_symbols & fetched_syms)
        available = required & recent_symbols
    coverage_ratio = len(available) / max(len(required), 1)
    if not allow_partial and (missing_benchmarks or (required and coverage_ratio < minimum_coverage)):
        when = f" for {through_session}" if through_session is not None else ""
        raise PartialRefreshError(
            f"Partial provider refresh blocked: {len(available)}/{len(required)} required symbols{when} "
            f"({coverage_ratio * 100:.1f}%, minimum {minimum_coverage * 100:.0f}%). "
            f"Missing benchmarks: {sorted(missing_benchmarks)}. "
            f"Existing {store.daily_prices_path} was left untouched. "
            f"Sample missing: {sorted(required - available)[:15]}"
        )

    preserved_syms = 0
    if existing is not None:
        previous = existing
        existing = _attach_security_ids(existing, sec_id_map)
        unsafe = _symbols_with_unsafe_price_splices(existing, fetched)
        if unsafe:
            if recheck_cb:
                recheck_cb(len(unsafe))
            # Fetch one internally consistent series for the affected symbols before publishing.
            prior_and_new = pl.concat([existing, fetched]).filter(pl.col("symbol").is_in(sorted(unsafe)))
            if through_session is not None:
                prior_and_new = prior_and_new.filter(pl.col("date") <= through_session)
            refresh_start = prior_and_new["date"].min().isoformat()
            refresh_end = (prior_and_new["date"].max() + timedelta(days=1)).isoformat()
            refreshed = active_provider.fetch_daily_prices(
                symbols=sorted(unsafe),
                start_date=refresh_start,
                end_date=refresh_end,
            )
            if through_session is not None and not refreshed.is_empty():
                refreshed = refreshed.filter(pl.col("date") <= through_session)
            key = ["symbol", "date"]
            if refreshed.is_empty() or not prior_and_new.join(
                refreshed.select(key), on=key, how="anti"
            ).is_empty():
                raise PartialRefreshError(
                    f"Could not refresh a consistent price history for {', '.join(sorted(unsafe))}; "
                    "existing prices were left untouched."
                )
            refreshed = _attach_security_ids(_upgrade_legacy_price_schema(refreshed), sec_id_map).filter(
                pl.col("symbol").is_in(sorted(unsafe))
            )
            fetched = pl.concat([fetched.filter(~pl.col("symbol").is_in(sorted(unsafe))), refreshed])
        existing_syms = set(existing["symbol"].unique().to_list())
        preserved_syms = len(existing_syms - fetched_syms)
        merged = (
            pl.concat([existing, fetched], how="vertical")
            .unique(subset=["symbol", "date"], keep="last")
            .sort(["symbol", "date"])
        )
    else:
        merged = fetched.unique(subset=["symbol", "date"], keep="last").sort(["symbol", "date"])

    if existing is not None and through_session is not None:
        # A repeat pull for the same session should retain the original artifact and provenance.
        columns = [name for name in PRICE_SCHEMA if name != "ingested_at"]
        if merged.select(columns).equals(previous.select(columns).sort(["symbol", "date"])):
            merged = previous
        else:
            store.write_parquet_atomic(merged, store.daily_prices_path)
    else:
        store.write_parquet_atomic(merged, store.daily_prices_path)

    retried_rec = getattr(active_provider, "last_retried_recovered", 0)
    summary = PriceIngestSummary(
        requested_symbols=len(unique_req),
        fetched_symbols=len(fetched_syms),
        retried_recovered_symbols=int(retried_rec),
        missing_symbols=missing_syms,
        preserved_from_existing_symbols=preserved_syms,
        total_rows=merged.height,
        total_symbols_in_store=merged.select("symbol").n_unique(),
    )
    return merged, summary
