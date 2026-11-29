"""Universe ingestion: S&P 500 constituents, Index/Sector ETFs, Cash ETF, and custom tickers."""

from __future__ import annotations

from datetime import UTC, date, datetime
from io import StringIO
from pathlib import Path

import pandas as pd
import polars as pl
import requests
import yfinance as yf

from quant_platform.config import UniverseConfig
from quant_platform.storage import LakehouseStore

# Map Yahoo Finance sector names to GICS sector names used by S&P 500 & Sector ETFs
YAHOO_TO_GICS_SECTOR: dict[str, str] = {
    "Technology": "Information Technology",
    "Financial Services": "Financials",
    "Healthcare": "Health Care",
    "Energy": "Energy",
    "Industrials": "Industrials",
    "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples",
    "Utilities": "Utilities",
    "Basic Materials": "Materials",
    "Real Estate": "Real Estate",
    "Communication Services": "Communication Services",
}


def _lookup_custom_metadata(symbol: str) -> tuple[str, str, str]:
    """Best-effort name & GICS sector lookup via yfinance for non-S&P 500 tickers."""
    try:
        info = yf.Ticker(symbol).info or {}
        name = str(info.get("shortName") or info.get("longName") or symbol).strip()
        raw_sec = str(info.get("sector") or "").strip()
        gics_sec = YAHOO_TO_GICS_SECTOR.get(raw_sec, raw_sec or "Custom Watchlist")
        industry = str(info.get("industry") or "Custom").strip()
        return name, gics_sec, industry
    except Exception:
        return symbol, "Custom Watchlist", "Custom"

WIKIPEDIA_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HTTP_HEADERS = {
    "User-Agent": (
        "personal-quant-platform/0.1.0 "
        "(personal research script; https://github.com/local/personal-quant-platform)"
    )
}


def normalize_yahoo_symbol(symbol: str) -> str:
    """Normalize ticker symbols for Yahoo Finance (e.g., BRK.B -> BRK-B)."""
    return symbol.strip().upper().replace(".", "-")


def fetch_sp500_constituents(
    raw_dir: Path | None = None,
    timeout: int = 20,
) -> pl.DataFrame:
    """Fetch current S&P 500 constituents from Wikipedia and snapshot raw HTML/CSV."""
    resp = requests.get(WIKIPEDIA_SP500_URL, headers=HTTP_HEADERS, timeout=timeout)
    resp.raise_for_status()

    tables = pd.read_html(StringIO(resp.text))
    if not tables:
        raise RuntimeError("No HTML tables found on Wikipedia S&P 500 page.")

    sp500_pd = tables[0].copy()
    required_cols = {"Symbol", "Security", "GICS Sector"}
    missing = required_cols - set(sp500_pd.columns)
    if missing:
        raise RuntimeError(f"Unexpected Wikipedia S&P 500 schema; missing columns: {sorted(missing)}")

    today_str = date.today().isoformat()
    if raw_dir is not None:
        raw_path = raw_dir / "universe" / f"sp500_{today_str}.csv"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        sp500_pd.to_csv(raw_path, index=False)

    sub_ind_col = "GICS Sub-Industry" if "GICS Sub-Industry" in sp500_pd.columns else None
    cik_col = "CIK" if "CIK" in sp500_pd.columns else None

    rows = []
    as_of = date.today()
    ingested_at = datetime.now(UTC)
    for _, row in sp500_pd.iterrows():
        raw_sym = str(row["Symbol"]).strip()
        rows.append(
            {
                "symbol": normalize_yahoo_symbol(raw_sym),
                "raw_symbol": raw_sym,
                "security_name": str(row["Security"]).strip(),
                "gics_sector": str(row["GICS Sector"]).strip(),
                "gics_sub_industry": str(row[sub_ind_col]).strip() if sub_ind_col else "",
                "cik": str(int(row[cik_col])).zfill(10)
                if cik_col and pd.notna(row[cik_col])
                else None,
                "asset_class": "equity",
                "as_of_date": as_of,
                "source": "wikipedia_sp500",
                "ingested_at": ingested_at,
            }
        )

    return pl.DataFrame(rows).unique(subset=["symbol"], keep="first")


def build_universe(
    cfg: UniverseConfig,
    store: LakehouseStore,
    sp500_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build and persist the unified security master Parquet table."""
    frames: list[pl.DataFrame] = []
    as_of = date.today()
    ingested_at = datetime.now(UTC)

    schema = {
        "symbol": pl.String,
        "raw_symbol": pl.String,
        "security_name": pl.String,
        "gics_sector": pl.String,
        "gics_sub_industry": pl.String,
        "cik": pl.String,
        "asset_class": pl.String,
        "as_of_date": pl.Date,
        "source": pl.String,
        "ingested_at": pl.Datetime("us", "UTC"),
    }

    if cfg.include_sp500:
        eq_df = sp500_df if sp500_df is not None else fetch_sp500_constituents(store.paths.raw_dir)
        frames.append(eq_df.cast(schema))

    extra_rows: list[dict[str, object]] = []
    for entry in cfg.index_etfs:
        sym = normalize_yahoo_symbol(entry.symbol)
        extra_rows.append(
            {
                "symbol": sym,
                "raw_symbol": entry.symbol,
                "security_name": entry.name,
                "gics_sector": "Index ETF",
                "gics_sub_industry": "Broad Market",
                "cik": None,
                "asset_class": "index_etf",
                "as_of_date": as_of,
                "source": "config_index_etfs",
                "ingested_at": ingested_at,
            }
        )

    for entry in cfg.sector_etfs:
        sym = normalize_yahoo_symbol(entry.symbol)
        extra_rows.append(
            {
                "symbol": sym,
                "raw_symbol": entry.symbol,
                "security_name": entry.name,
                "gics_sector": "Sector ETF",
                "gics_sub_industry": entry.name,
                "cik": None,
                "asset_class": "sector_etf",
                "as_of_date": as_of,
                "source": "config_sector_etfs",
                "ingested_at": ingested_at,
            }
        )

    if cfg.cash_etf:
        cash_sym = normalize_yahoo_symbol(cfg.cash_etf)
        extra_rows.append(
            {
                "symbol": cash_sym,
                "raw_symbol": cfg.cash_etf,
                "security_name": f"{cash_sym} (Cash / T-Bill ETF)",
                "gics_sector": "Cash / Treasury",
                "gics_sub_industry": "0-3M T-Bills",
                "cik": None,
                "asset_class": "cash_etf",
                "as_of_date": as_of,
                "source": "config_cash_etf",
                "ingested_at": ingested_at,
            }
        )

    existing_syms: set[str] = set()
    for f in frames:
        existing_syms.update(f["symbol"].to_list())
    for r in extra_rows:
        existing_syms.add(str(r["symbol"]))

    all_custom = list(dict.fromkeys([*cfg.custom_tickers, *cfg.watchlist, *cfg.positions]))
    for ticker in all_custom:
        sym = normalize_yahoo_symbol(ticker)
        if sym in existing_syms:
            continue
        existing_syms.add(sym)
        sec_name, gics_sec, sub_ind = _lookup_custom_metadata(sym)
        extra_rows.append(
            {
                "symbol": sym,
                "raw_symbol": ticker,
                "security_name": sec_name,
                "gics_sector": gics_sec,
                "gics_sub_industry": sub_ind,
                "cik": None,
                "asset_class": "equity",
                "as_of_date": as_of,
                "source": "config_custom_tickers",
                "ingested_at": ingested_at,
            }
        )

    if extra_rows:
        frames.append(pl.DataFrame(extra_rows, schema=schema))

    if not frames:
        raise ValueError("Universe configuration produced 0 symbols.")

    universe = (
        pl.concat(frames, how="vertical")
        .unique(subset=["symbol"], keep="first")
        .sort(["asset_class", "symbol"])
    )
    store.write_parquet_atomic(universe, store.universe_path)
    return universe
