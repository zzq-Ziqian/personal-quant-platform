"""Risk-free / cash yield ingestion from FRED (DGS3MO) with SGOV integration."""

from __future__ import annotations

from datetime import UTC, date, datetime
from io import StringIO

import polars as pl
import requests

from quant_platform.config import IngestConfig
from quant_platform.storage import LakehouseStore

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def fetch_fred_risk_free(
    series: str = "DGS3MO",
    start_date: str = "2015-01-01",
    raw_dir=None,
    timeout: int = 20,
) -> pl.DataFrame:
    """Download a daily Treasury yield series from FRED (no API key required)."""
    url = FRED_CSV_URL.format(series=series)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()

    if raw_dir is not None:
        raw_path = raw_dir / "fred" / f"{series}_{date.today().isoformat()}.csv"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(resp.text, encoding="utf-8")

    df = pl.read_csv(
        StringIO(resp.text),
        null_values=[".", ""],
    )
    date_col, val_col = df.columns[0], df.columns[1]
    ingested_at = datetime.now(UTC)

    cleaned = (
        df.rename({date_col: "date", val_col: "rf_annual_pct"})
        .with_columns(
            pl.col("date").str.to_date("%Y-%m-%d"),
            pl.col("rf_annual_pct").cast(pl.Float64),
        )
        .filter(pl.col("date") >= date.fromisoformat(start_date))
        .sort("date")
        .with_columns(pl.col("rf_annual_pct").forward_fill().backward_fill())
        .with_columns(
            (pl.col("rf_annual_pct") / 100.0).alias("rf_annual_rate"),
            ((1.0 + pl.col("rf_annual_pct") / 100.0).pow(1.0 / 252.0) - 1.0).alias(
                "rf_daily_return"
            ),
            pl.lit(f"fred_{series}").alias("source"),
            pl.lit(ingested_at).alias("ingested_at"),
        )
        .select(
            [
                "date",
                "rf_annual_rate",
                "rf_daily_return",
                "source",
                "ingested_at",
            ]
        )
    )
    return cleaned


def ingest_risk_free(
    cfg: IngestConfig,
    store: LakehouseStore,
    start_date: str | None = None,
) -> pl.DataFrame:
    """Ingest FRED risk-free series and save to curated Parquet."""
    rf_df = fetch_fred_risk_free(
        series=cfg.fred_rf_series,
        start_date=start_date or cfg.start_date,
        raw_dir=store.paths.raw_dir,
    )
    store.write_parquet_atomic(rf_df, store.risk_free_path)
    return rf_df
