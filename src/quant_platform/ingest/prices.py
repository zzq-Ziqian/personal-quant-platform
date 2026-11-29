"""Daily OHLCV + total-return price ingestion behind a swappable provider protocol."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

import pandas as pd
import polars as pl
import yfinance as yf

from quant_platform.config import IngestConfig
from quant_platform.storage import LakehouseStore

PRICE_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date,
    "symbol": pl.String,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "adj_close": pl.Float64,
    "volume": pl.Int64,
    "provider": pl.String,
    "ingested_at": pl.Datetime("us", "UTC"),
}


class PriceProvider(Protocol):
    """Protocol for price data providers (swap yfinance for Tiingo/Polygon/Sharadar later)."""

    name: str

    def fetch_daily_prices(
        self,
        symbols: list[str],
        start_date: str,
        end_date: str | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> pl.DataFrame: ...


def _extract_ticker_frame(
    raw_df: pd.DataFrame,
    symbol: str,
    multi_ticker: bool,
    ingested_at: datetime,
    provider_name: str,
) -> pl.DataFrame | None:
    """Normalize a single ticker slice from yfinance download output."""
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
            # yfinance >= 0.2.50 / 1.x may return MultiIndex even for 1 ticker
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
    adj_close_col = col_lookup.get("adj close") or close_col
    if close_col is None or adj_close_col is None:
        return None

    idx = pd.to_datetime(sub.index).tz_localize(None)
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
            "close": pd.to_numeric(sub[close_col], errors="coerce"),
            "adj_close": pd.to_numeric(sub[adj_close_col], errors="coerce"),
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

    df = pl.from_pandas(normalized)
    return df.with_columns(
        pl.lit(provider_name).alias("provider"),
        pl.lit(ingested_at).alias("ingested_at"),
    ).cast(PRICE_SCHEMA)


class YFinanceProvider:
    """Free Yahoo Finance daily price provider with chunked downloads and retries."""

    name = "yfinance"

    def __init__(self, batch_size: int = 50, max_retries: int = 3) -> None:
        self.batch_size = batch_size
        self.max_retries = max_retries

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
        done = 0

        for batch in chunks:
            raw_df: pd.DataFrame | None = None
            last_err: Exception | None = None
            for attempt in range(1, self.max_retries + 1):
                try:
                    raw_df = yf.download(
                        tickers=batch if len(batch) > 1 else batch[0],
                        start=start_date,
                        end=end_date,
                        auto_adjust=False,
                        actions=False,
                        group_by="ticker",
                        threads=True,
                        progress=False,
                    )
                    break
                except Exception as exc:  # pragma: no cover - network retry path
                    last_err = exc
                    time.sleep(1.5 * attempt)

            if raw_df is None and last_err is not None:
                raise RuntimeError(f"Failed to download price batch {batch[:3]}...: {last_err}")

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

            done += len(batch)
            if progress_cb is not None:
                progress_cb(done, len(unique_symbols))

        if not frames:
            return pl.DataFrame(schema=PRICE_SCHEMA)

        return (
            pl.concat(frames, how="vertical")
            .unique(subset=["symbol", "date"], keep="last")
            .sort(["symbol", "date"])
        )


def ingest_prices(
    symbols: list[str],
    cfg: IngestConfig,
    store: LakehouseStore,
    provider: PriceProvider | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> pl.DataFrame:
    """Fetch daily OHLCV + adjusted close prices and write curated Parquet."""
    active_provider = provider or YFinanceProvider(
        batch_size=cfg.batch_size,
        max_retries=cfg.max_retries,
    )
    prices = active_provider.fetch_daily_prices(
        symbols=symbols,
        start_date=start_date or cfg.start_date,
        end_date=end_date,
        progress_cb=progress_cb,
    )
    if prices.is_empty():
        raise RuntimeError("Price ingestion returned 0 rows.")

    store.write_parquet_atomic(prices, store.daily_prices_path)
    return prices
