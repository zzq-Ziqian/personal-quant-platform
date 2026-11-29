"""Versioned point-in-time S&P 500 membership, stable security IDs, and dated ticker aliases."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import requests

from quant_platform.config import IngestConfig
from quant_platform.storage import LakehouseStore

DEFAULT_FJA_SP500_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
)


@dataclass(frozen=True)
class TickerAliasSpec:
    alias_symbol: str
    canonical_symbol: str
    effective_start: date | None
    effective_end: date | None
    reason: str
    source: str = "curated_sp500_aliases"


# Curated dated ticker aliases for 2015+ S&P 500 renames & Yahoo symbol normalizations.
# Security IDs are per tradable security (separate from issuer CIK so GOOG != GOOGL).
KNOWN_TICKER_ALIASES: tuple[TickerAliasSpec, ...] = (
    TickerAliasSpec("BF.B", "BF-B", None, None, "yahoo_dot_normalization"),
    TickerAliasSpec("BRK.B", "BRK-B", None, None, "yahoo_dot_normalization"),
    TickerAliasSpec("FB", "META", date(2012, 5, 18), date(2022, 6, 8), "ticker_rename"),
    TickerAliasSpec("ANTM", "ELV", date(2014, 12, 3), date(2022, 6, 27), "ticker_rename"),
    TickerAliasSpec("WLTW", "WTW", date(2016, 1, 5), date(2022, 1, 9), "ticker_rename"),
    TickerAliasSpec("PKI", "RVTY", date(1990, 1, 1), date(2023, 5, 15), "ticker_rename"),
    TickerAliasSpec("RE", "EG", date(1995, 10, 1), date(2023, 7, 9), "ticker_rename"),
    TickerAliasSpec("FLT", "CPAY", date(2010, 12, 15), date(2024, 3, 24), "ticker_rename"),
    TickerAliasSpec("CTL", "LUMN", date(1990, 1, 1), date(2020, 9, 17), "ticker_rename"),
    TickerAliasSpec("SYMC", "GEN", date(1990, 1, 1), date(2019, 11, 4), "ticker_rename"),
    TickerAliasSpec("NLOK", "GEN", date(2019, 11, 5), date(2022, 11, 7), "ticker_rename"),
    TickerAliasSpec("HRS", "LHX", date(1980, 1, 1), date(2019, 6, 30), "successor_ticker"),
    # Historical listings with recycled tickers have no verified Yahoo series.
    TickerAliasSpec("SNDK", "SNDK@2016", None, date(2016, 12, 31), "recycled_ticker"),
    TickerAliasSpec("DOC", "DOC@2024", None, date(2024, 2, 29), "recycled_ticker"),
    TickerAliasSpec("ADS", "BFH", date(2001, 6, 8), date(2022, 3, 22), "ticker_rename"),
    TickerAliasSpec("JEC", "J", date(1990, 1, 1), date(2019, 12, 9), "ticker_rename"),
    TickerAliasSpec("TMK", "GL", date(1980, 1, 1), date(2019, 8, 8), "ticker_rename"),
)

TICKER_ALIASES_SCHEMA: dict[str, pl.DataType] = {
    "security_id": pl.String,
    "alias_symbol": pl.String,
    "canonical_symbol": pl.String,
    "effective_start": pl.Date,
    "effective_end": pl.Date,
    "reason": pl.String,
    "source": pl.String,
}

PIT_MEMBERSHIP_SCHEMA: dict[str, pl.DataType] = {
    "security_id": pl.String,
    "symbol": pl.String,
    "raw_symbol": pl.String,
    "effective_start": pl.Date,
    "effective_end": pl.Date,
    "is_active_at_coverage_end": pl.Boolean,
    "membership_source": pl.String,
    "source_version": pl.String,
    "source_sha256": pl.String,
    "coverage_start": pl.Date,
    "coverage_end": pl.Date,
    "ingested_at": pl.Datetime("us", "UTC"),
}


def make_security_id(asset_class: str, canonical_symbol: str) -> str:
    """Stable security identifier per tradable instrument (separate from issuer CIK)."""
    clean = canonical_symbol.strip().upper().replace(".", "-")
    prefix = {
        "equity": "eq",
        "index_etf": "etf",
        "sector_etf": "etf",
        "cash_etf": "etf",
    }.get(asset_class, "sec")
    return f"sec:{prefix}:{clean}"


def build_ticker_aliases_table(
    extra_specs: list[TickerAliasSpec] | None = None,
) -> pl.DataFrame:
    """Build curated dated ticker alias mapping table."""
    specs = list(KNOWN_TICKER_ALIASES) + (extra_specs or [])
    rows = []
    for spec in specs:
        canon = spec.canonical_symbol.strip().upper().replace(".", "-")
        rows.append(
            {
                "security_id": make_security_id("equity", canon),
                "alias_symbol": spec.alias_symbol.strip().upper(),
                "canonical_symbol": canon,
                "effective_start": spec.effective_start,
                "effective_end": spec.effective_end,
                "reason": spec.reason,
                "source": spec.source,
            }
        )
    return (
        pl.DataFrame(rows, schema=TICKER_ALIASES_SCHEMA)
        .unique(subset=["alias_symbol", "canonical_symbol", "effective_start"], keep="first")
        .sort(["canonical_symbol", "alias_symbol"])
    )


def resolve_canonical_symbol(
    raw_symbol: str,
    as_of: date | None = None,
    aliases_df: pl.DataFrame | None = None,
) -> tuple[str, str]:
    """Resolve raw historical symbol as-of a date -> (canonical_symbol, security_id)."""
    clean_raw = raw_symbol.strip().upper()
    norm = clean_raw.replace(".", "-")

    if aliases_df is not None and not aliases_df.is_empty():
        for row in aliases_df.iter_rows(named=True):
            if row["alias_symbol"] in (clean_raw, norm):
                s_d = row["effective_start"]
                e_d = row["effective_end"]
                if as_of is None or (
                    (s_d is None or as_of >= s_d) and (e_d is None or as_of <= e_d)
                ):
                    canon = str(row["canonical_symbol"])
                    return canon, str(row["security_id"])
        return norm, make_security_id("equity", norm)

    for spec in KNOWN_TICKER_ALIASES:
        if spec.alias_symbol in (clean_raw, norm):
            if as_of is None or (
                (spec.effective_start is None or as_of >= spec.effective_start)
                and (spec.effective_end is None or as_of <= spec.effective_end)
            ):
                canon = spec.canonical_symbol.strip().upper().replace(".", "-")
                return canon, make_security_id("equity", canon)

    return norm, make_security_id("equity", norm)


def parse_fja_sp500_csv(
    csv_text: str,
    source_sha256: str,
    source_name: str = "fja05680_sp500_seed",
    source_version: str | None = None,
    aliases_df: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Parse `date,tickers` historical membership snapshots into versioned effective intervals."""
    reader = csv.DictReader(io.StringIO(csv_text))
    snapshots: list[tuple[date, dict[str, tuple[str, str]]]] = []
    dated_aliases = set(aliases_df["alias_symbol"]) if aliases_df is not None else {
        spec.alias_symbol for spec in KNOWN_TICKER_ALIASES
    }
    plain_symbols: dict[str, tuple[str, str]] = {}

    for row in reader:
        d_str = (row.get("date") or "").strip()
        t_str = (row.get("tickers") or "").strip()
        if not d_str or not t_str:
            continue
        snap_date = date.fromisoformat(d_str[:10])
        members: dict[str, tuple[str, str]] = {}
        for raw_t in t_str.split(","):
            raw_clean = raw_t.strip().upper()
            if not raw_clean:
                continue
            if raw_clean in dated_aliases or raw_clean.replace(".", "-") in dated_aliases:
                canon, sec_id = resolve_canonical_symbol(raw_clean, as_of=snap_date, aliases_df=aliases_df)
            else:
                if raw_clean not in plain_symbols:
                    canon = raw_clean.upper().replace(".", "-")
                    plain_symbols[raw_clean] = (canon, make_security_id("equity", canon))
                canon, sec_id = plain_symbols[raw_clean]
            if sec_id in members and members[sec_id][1] != raw_clean:
                raise ValueError(
                    f"{snap_date}: {members[sec_id][1]} and {raw_clean} resolve to the same security {sec_id}."
                )
            members[sec_id] = (canon, raw_clean)
        if members:
            snapshots.append((snap_date, members))

    if not snapshots:
        raise ValueError("Parsed 0 valid snapshots from historical S&P 500 membership CSV.")

    snapshots.sort(key=lambda x: x[0])
    cov_start = snapshots[0][0]
    cov_end = snapshots[-1][0]
    counts = [len(m) for _, m in snapshots]
    ver = source_version or f"fja05680_{cov_start.isoformat()}_to_{cov_end.isoformat()}"
    ingested_at = datetime.now(UTC)

    # Convert snapshots into non-overlapping [effective_start, effective_end] intervals
    # Open intervals: sec_id -> (effective_start, canonical_symbol, first_raw_symbol)
    open_intervals: dict[str, tuple[date, str, str]] = {}
    interval_rows: list[dict[str, Any]] = []

    for snap_date, members in snapshots:
        current_ids = set(members.keys())
        prev_ids = set(open_intervals.keys())

        # Closed memberships (present previously, absent on snap_date)
        for sec_id in prev_ids - current_ids:
            eff_start, canon, raw_sym = open_intervals.pop(sec_id)
            eff_end = max(eff_start, snap_date - timedelta(days=1))
            interval_rows.append(
                {
                    "security_id": sec_id,
                    "symbol": canon,
                    "raw_symbol": raw_sym,
                    "effective_start": eff_start,
                    "effective_end": eff_end,
                    "is_active_at_coverage_end": False,
                    "membership_source": source_name,
                    "source_version": ver,
                    "source_sha256": source_sha256,
                    "coverage_start": cov_start,
                    "coverage_end": cov_end,
                    "ingested_at": ingested_at,
                }
            )

        # Newly entered memberships
        for sec_id in current_ids - prev_ids:
            canon, raw_sym = members[sec_id]
            open_intervals[sec_id] = (snap_date, canon, raw_sym)

    # Close remaining active intervals explicitly at coverage_end (never silently extrapolate!)
    for sec_id, (eff_start, canon, raw_sym) in open_intervals.items():
        interval_rows.append(
            {
                "security_id": sec_id,
                "symbol": canon,
                "raw_symbol": raw_sym,
                "effective_start": eff_start,
                "effective_end": cov_end,
                "is_active_at_coverage_end": True,
                "membership_source": source_name,
                "source_version": ver,
                "source_sha256": source_sha256,
                "coverage_start": cov_start,
                "coverage_end": cov_end,
                "ingested_at": ingested_at,
            }
        )

    df = pl.DataFrame(interval_rows, schema=PIT_MEMBERSHIP_SCHEMA).sort(
        ["security_id", "effective_start"]
    )

    counts_2015 = [len(m) for d, m in snapshots if d >= date(2015, 1, 1)]
    meta = {
        "source_name": source_name,
        "source_version": ver,
        "source_sha256": source_sha256,
        "coverage_start": cov_start.isoformat(),
        "coverage_end": cov_end.isoformat(),
        "snapshot_count": len(snapshots),
        "unique_securities_all_time": df.select("security_id").n_unique(),
        "min_member_count_all_time": int(min(counts)),
        "median_member_count_all_time": int(round(float(np.median(counts)))),
        "max_member_count_all_time": int(max(counts)),
        "min_member_count_2015_plus": int(min(counts_2015)) if counts_2015 else None,
        "max_member_count_2015_plus": int(max(counts_2015)) if counts_2015 else None,
        "gap_notes": (
            f"Community seed starts {cov_start.isoformat()} ({counts[0]} names) and ends "
            f"{cov_end.isoformat()}. Dates after {cov_end.isoformat()} are outside seed coverage "
            "and must be validated against official S&P effective-date notices."
        ),
        "fetched_at_utc": ingested_at.isoformat(),
    }
    return df, meta


def ingest_pit_membership(
    cfg: IngestConfig,
    store: LakehouseStore,
    csv_text_override: str | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Download/cache fja05680/sp500 historical seed and write pit_sp500_membership + aliases."""
    raw_dir = store.paths.raw_dir / "membership"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_csv_path = raw_dir / "fja05680_sp500_updated.csv"
    raw_meta_path = raw_dir / "fja05680_sp500_updated.meta.json"

    if csv_text_override is not None:
        csv_text = csv_text_override
    else:
        cache_fresh = (
            raw_csv_path.exists()
            and cfg.pit_membership_refresh_days > 0
            and (time.time() - raw_csv_path.stat().st_mtime)
            <= cfg.pit_membership_refresh_days * 86400
        )
        if cache_fresh:
            csv_text = raw_csv_path.read_text(encoding="utf-8")
        else:
            resp = requests.get(cfg.pit_membership_url, timeout=30)
            resp.raise_for_status()
            csv_text = resp.text

    sha256 = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    aliases_df = build_ticker_aliases_table()
    pit_df, meta = parse_fja_sp500_csv(
        csv_text=csv_text,
        source_sha256=sha256,
        aliases_df=aliases_df,
    )
    meta["source_url"] = cfg.pit_membership_url
    snapshot_path = raw_dir / f"{sha256}.csv"
    if not snapshot_path.exists():
        snapshot_path.write_text(csv_text, encoding="utf-8")
    if csv_text_override is not None or not cache_fresh:
        raw_csv_path.write_text(csv_text, encoding="utf-8")
    raw_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    store.write_parquet_atomic(aliases_df, store.ticker_aliases_path)
    store.write_parquet_atomic(pit_df, store.pit_membership_path)
    return pit_df, meta


def active_sp500_members_on_date(
    pit_membership: pl.DataFrame,
    as_of: date,
) -> tuple[set[str], str]:
    """Return active security_ids on `as_of` and explicit coverage status."""
    if pit_membership.is_empty():
        return set(), "empty_membership"
    cov_start = pit_membership["coverage_start"].min()
    cov_end = pit_membership["coverage_end"].max()
    if as_of < cov_start:
        return set(), "before_coverage_start"
    if as_of > cov_end:
        return set(), "after_coverage_end_gap"
    active = pit_membership.filter(
        (pl.col("effective_start") <= as_of) & (pl.col("effective_end") >= as_of)
    )
    return set(active["security_id"].to_list()), "covered"


def historical_sp500_symbols_since(
    pit_membership: pl.DataFrame,
    start_date: date,
) -> pl.DataFrame:
    """Return distinct (security_id, symbol, raw_symbol) that were S&P 500 members >= start_date."""
    return (
        pit_membership.filter(pl.col("effective_end") >= start_date)
        .select(["security_id", "symbol", "raw_symbol"])
        .unique(subset=["security_id"], keep="last")
        .sort("symbol")
    )
