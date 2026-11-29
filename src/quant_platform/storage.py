"""Parquet lakehouse storage helpers and DuckDB SQL query interface."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from quant_platform.config import PathsConfig


class LakehouseStore:
    """Manages raw, curated, feature, and run artifact paths on local Parquet storage."""

    def __init__(self, paths: PathsConfig) -> None:
        self.paths = paths

    @property
    def universe_path(self) -> Path:
        return self.paths.curated_dir / "universe.parquet"

    @property
    def daily_prices_path(self) -> Path:
        return self.paths.curated_dir / "daily_prices.parquet"

    @property
    def risk_free_path(self) -> Path:
        return self.paths.curated_dir / "risk_free.parquet"

    @property
    def pit_fundamentals_path(self) -> Path:
        return self.paths.curated_dir / "pit_fundamentals.parquet"

    @property
    def features_path(self) -> Path:
        return self.paths.features_dir / "equity_features.parquet"

    def ensure_dirs(self) -> None:
        for directory in (
            self.paths.raw_dir,
            self.paths.curated_dir,
            self.paths.features_dir,
            self.paths.runs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def write_parquet_atomic(df: pl.DataFrame, target: Path) -> Path:
        """Write Parquet atomically via temp file + rename to avoid partial files."""
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.stem}_",
            suffix=".parquet",
            dir=target.parent,
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            df.write_parquet(tmp_path, compression="zstd")
            tmp_path.replace(target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        return target

    def create_run_dir(self, prefix: str) -> Path:
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_dir = self.paths.runs_dir / f"{prefix}_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    @staticmethod
    def write_json(data: dict[str, Any], path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, default=str)
        return path

    def duckdb_connection(self) -> duckdb.DuckDBPyConnection:
        """Open an in-memory DuckDB connection with Parquet tables registered as views."""
        con = duckdb.connect(database=":memory:")
        table_map = {
            "universe": self.universe_path,
            "daily_prices": self.daily_prices_path,
            "risk_free": self.risk_free_path,
            "pit_fundamentals": self.pit_fundamentals_path,
            "equity_features": self.features_path,
        }
        for view_name, parquet_path in table_map.items():
            if parquet_path.exists():
                escaped = str(parquet_path).replace("'", "''")
                con.execute(
                    f"CREATE OR REPLACE VIEW {view_name} AS "
                    f"SELECT * FROM read_parquet('{escaped}')"
                )
        return con

    def query_sql(self, sql: str) -> pl.DataFrame:
        """Execute an ad-hoc DuckDB SQL query against registered Parquet views."""
        con = self.duckdb_connection()
        try:
            arrow_table = con.sql(sql).to_arrow_table()
            return pl.from_arrow(arrow_table)
        finally:
            con.close()
