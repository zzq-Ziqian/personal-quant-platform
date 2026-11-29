"""Universe & Security Master ingestion: S&P 500 (current + PIT historical), ETFs, and watchlist."""

from __future__ import annotations

from datetime import UTC, date, datetime
from io import StringIO
from pathlib import Path

import pandas as pd
import polars as pl
import requests
import yfinance as yf

from quant_platform.config import UniverseConfig
from quant_platform.ingest.membership import (
    build_ticker_aliases_table,
    historical_sp500_symbols_since,
    make_security_id,
)
from quant_platform.storage import LakehouseStore

WIKIPEDIA_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HTTP_HEADERS = {
    "User-Agent": (
        "personal-quant-platform/0.2.0 "
        "(personal research script; https://github.com/local/personal-quant-platform)"
    )
}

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

UNIVERSE_SCHEMA: dict[str, pl.DataType] = {
    "security_id": pl.String,
    "symbol": pl.String,
    "raw_symbol": pl.String,
    "security_name": pl.String,
    "gics_sector": pl.String,
    "gics_sub_industry": pl.String,
    "cik": pl.String,
    "asset_class": pl.String,
    "is_sp500_current": pl.Boolean,
    "is_sp500_historical": pl.Boolean,
    "is_custom_watchlist": pl.Boolean,
    "as_of_date": pl.Date,
    "source": pl.String,
    "ingested_at": pl.Datetime("us", "UTC"),
}


def normalize_yahoo_symbol(symbol: str) -> str:
    """Normalize ticker symbols for Yahoo Finance (e.g., BRK.B -> BRK-B)."""
    return symbol.strip().upper().replace(".", "-")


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


def fetch_sp500_constituents(
    raw_dir: Path | None = None,
    timeout: int = 20,
) -> pl.DataFrame:
    """Fetch current S&P 500 constituents from Wikipedia and snapshot raw CSV."""
    resp = requests.get(WIKIPEDIA_SP500_URL, headers=HTTP_HEADERS, timeout=timeout)
    resp.raise_for_status()

    tables = pd.read_html(StringIO(resp.text))
    if not tables:
        raise RuntimeError("No HTML tables found on Wikipedia S&P 500 page.")

    sp500_pd = tables[0].copy()
    required_cols = {"Symbol", "Security", "GICS Sector"}
    missing = required_cols - set(sp500_pd.columns)
    if missing:
        raise RuntimeError(
            f"Unexpected Wikipedia S&P 500 schema; missing columns: {sorted(missing)}"
        )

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
        sym = normalize_yahoo_symbol(raw_sym)
        rows.append(
            {
                "security_id": make_security_id("equity", sym),
                "symbol": sym,
                "raw_symbol": raw_sym,
                "security_name": str(row["Security"]).strip(),
                "gics_sector": str(row["GICS Sector"]).strip(),
                "gics_sub_industry": str(row[sub_ind_col]).strip() if sub_ind_col else "",
                "cik": str(int(row[cik_col])).zfill(10)
                if cik_col and pd.notna(row[cik_col])
                else None,
                "asset_class": "equity",
                "is_sp500_current": True,
                "is_sp500_historical": True,
                "is_custom_watchlist": False,
                "as_of_date": as_of,
                "source": "wikipedia_sp500",
                "ingested_at": ingested_at,
            }
        )

    return pl.DataFrame(rows, schema=UNIVERSE_SCHEMA).unique(subset=["symbol"], keep="first")


def build_universe(
    cfg: UniverseConfig,
    store: LakehouseStore,
    sp500_df: pl.DataFrame | None = None,
    pit_membership: pl.DataFrame | None = None,
    historical_start_date: str = "2015-01-01",
    lookup_custom_meta: bool = True,
    include_historical: bool = True,
) -> pl.DataFrame:
    """Build and persist universe.parquet, security_master.parquet, and ticker_aliases.parquet."""
    frames: list[pl.DataFrame] = []
    as_of = date.today()
    ingested_at = datetime.now(UTC)

    watchlist_set = {
        normalize_yahoo_symbol(t) for t in (*cfg.custom_tickers, *cfg.watchlist, *cfg.positions) if t.strip()
    }

    if cfg.include_sp500:
        eq_df = sp500_df if sp500_df is not None else fetch_sp500_constituents(store.paths.raw_dir)
        # Ensure all new columns exist even if caller passed a minimal synthetic frame
        if "security_id" not in eq_df.columns:
            eq_df = eq_df.with_columns(
                pl.col("symbol")
                .map_elements(lambda s: make_security_id("equity", str(s)), return_dtype=pl.String)
                .alias("security_id")
            )
        if "is_sp500_current" not in eq_df.columns:
            eq_df = eq_df.with_columns(pl.lit(True).alias("is_sp500_current"))
        if "is_sp500_historical" not in eq_df.columns:
            eq_df = eq_df.with_columns(pl.lit(True).alias("is_sp500_historical"))
        eq_df = eq_df.with_columns(
            pl.col("symbol").is_in(list(watchlist_set)).alias("is_custom_watchlist")
        )
        frames.append(eq_df.select(list(UNIVERSE_SCHEMA.keys())).cast(UNIVERSE_SCHEMA))

    extra_rows: list[dict[str, object]] = []
    for entry in cfg.index_etfs:
        sym = normalize_yahoo_symbol(entry.symbol)
        extra_rows.append(
            {
                "security_id": make_security_id("index_etf", sym),
                "symbol": sym,
                "raw_symbol": entry.symbol,
                "security_name": entry.name,
                "gics_sector": "Index ETF",
                "gics_sub_industry": "Broad Market",
                "cik": None,
                "asset_class": "index_etf",
                "is_sp500_current": False,
                "is_sp500_historical": False,
                "is_custom_watchlist": sym in watchlist_set,
                "as_of_date": as_of,
                "source": "config_index_etfs",
                "ingested_at": ingested_at,
            }
        )

    for entry in cfg.sector_etfs:
        sym = normalize_yahoo_symbol(entry.symbol)
        extra_rows.append(
            {
                "security_id": make_security_id("sector_etf", sym),
                "symbol": sym,
                "raw_symbol": entry.symbol,
                "security_name": entry.name,
                "gics_sector": "Sector ETF",
                "gics_sub_industry": entry.name,
                "cik": None,
                "asset_class": "sector_etf",
                "is_sp500_current": False,
                "is_sp500_historical": False,
                "is_custom_watchlist": sym in watchlist_set,
                "as_of_date": as_of,
                "source": "config_sector_etfs",
                "ingested_at": ingested_at,
            }
        )

    if cfg.cash_etf:
        cash_sym = normalize_yahoo_symbol(cfg.cash_etf)
        extra_rows.append(
            {
                "security_id": make_security_id("cash_etf", cash_sym),
                "symbol": cash_sym,
                "raw_symbol": cfg.cash_etf,
                "security_name": f"{cash_sym} (Cash / T-Bill ETF)",
                "gics_sector": "Cash / Treasury",
                "gics_sub_industry": "0-3M T-Bills",
                "cik": None,
                "asset_class": "cash_etf",
                "is_sp500_current": False,
                "is_sp500_historical": False,
                "is_custom_watchlist": False,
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

    # Include non-S&P 500 custom/watchlist tickers (explicitly flagged is_sp500_current=False!)
    all_custom = list(dict.fromkeys([*cfg.custom_tickers, *cfg.watchlist, *cfg.positions]))
    for ticker in all_custom:
        sym = normalize_yahoo_symbol(ticker)
        if sym in existing_syms:
            continue
        existing_syms.add(sym)
        if lookup_custom_meta:
            sec_name, gics_sec, sub_ind = _lookup_custom_metadata(sym)
        else:
            sec_name, gics_sec, sub_ind = sym, "Custom Watchlist", "Custom"
        extra_rows.append(
            {
                "security_id": make_security_id("equity", sym),
                "symbol": sym,
                "raw_symbol": ticker,
                "security_name": sec_name,
                "gics_sector": gics_sec,
                "gics_sub_industry": sub_ind,
                "cik": None,
                "asset_class": "equity",
                "is_sp500_current": False,
                "is_sp500_historical": False,
                "is_custom_watchlist": True,
                "as_of_date": as_of,
                "source": "config_custom_tickers",
                "ingested_at": ingested_at,
            }
        )

    # Include former / historical S&P 500 members from PIT membership seed (>= historical_start_date)
    pit_df = pit_membership
    if include_historical and pit_df is None and store.pit_membership_path.exists():
        pit_df = pl.read_parquet(store.pit_membership_path)
    if cfg.include_sp500 and include_historical and pit_df is not None and not pit_df.is_empty():
        hist_start = date.fromisoformat(historical_start_date)
        hist_members = historical_sp500_symbols_since(pit_df, hist_start)
        for row in hist_members.iter_rows(named=True):
            sym = str(row["symbol"])
            if sym in existing_syms:
                continue
            existing_syms.add(sym)
            extra_rows.append(
                {
                    "security_id": str(row["security_id"]),
                    "symbol": sym,
                    "raw_symbol": str(row["raw_symbol"]),
                    "security_name": f"{sym} (Former S&P 500)",
                    "gics_sector": "Former S&P 500",
                    "gics_sub_industry": "Historical Member",
                    "cik": None,
                    "asset_class": "equity",
                    "is_sp500_current": False,
                    "is_sp500_historical": True,
                    "is_custom_watchlist": sym in watchlist_set,
                    "as_of_date": as_of,
                    "source": "pit_sp500_historical_seed",
                    "ingested_at": ingested_at,
                }
            )

    if extra_rows:
        frames.append(pl.DataFrame(extra_rows, schema=UNIVERSE_SCHEMA))

    if not frames:
        raise ValueError("Universe configuration produced 0 symbols.")

    universe = (
        pl.concat(frames, how="vertical")
        .unique(subset=["symbol"], keep="first")
        .sort(["asset_class", "symbol"])
    )
    store.write_parquet_atomic(universe, store.universe_path)

    # Persist canonical security_master.parquet (explicit issuer_cik separate from security_id)
    sec_master = universe.rename({"symbol": "canonical_symbol", "cik": "issuer_cik"}).select(
        [
            "security_id",
            "canonical_symbol",
            "issuer_cik",
            "security_name",
            "gics_sector",
            "gics_sub_industry",
            "asset_class",
            "is_sp500_current",
            "is_sp500_historical",
            "is_custom_watchlist",
            "source",
            "ingested_at",
        ]
    )
    store.write_parquet_atomic(sec_master, store.security_master_path)

    if not store.ticker_aliases_path.exists():
        store.write_parquet_atomic(build_ticker_aliases_table(), store.ticker_aliases_path)

    return universe
