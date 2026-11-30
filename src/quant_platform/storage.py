"""Parquet lakehouse storage helpers, input manifests, and DuckDB SQL query interface."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import local
from typing import Any

import duckdb
import polars as pl

from quant_platform.config import PathsConfig


class LakehouseBusy(RuntimeError):
    """Another process is writing research data for this lakehouse."""


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest for any local file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def current_git_sha(cwd: Path | None = None) -> str | None:
    """Best-effort short git HEAD SHA for run reproducibility manifests."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


class LakehouseStore:
    """Manages raw, curated, feature, and run artifact paths on local Parquet storage."""

    def __init__(self, paths: PathsConfig) -> None:
        self.paths = paths
        self._update_state = local()

    @property
    def universe_path(self) -> Path:
        return self.paths.curated_dir / "universe.parquet"

    @property
    def security_master_path(self) -> Path:
        return self.paths.curated_dir / "security_master.parquet"

    @property
    def ticker_aliases_path(self) -> Path:
        return self.paths.curated_dir / "ticker_aliases.parquet"

    @property
    def pit_membership_path(self) -> Path:
        return self.paths.curated_dir / "pit_sp500_membership.parquet"

    @property
    def corporate_exits_path(self) -> Path:
        return self.paths.curated_dir / "corporate_exits.parquet"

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

    @contextmanager
    def update_lock(self) -> Iterator[None]:
        """Serialize dependent lakehouse writes, including nested CLI invocations."""
        if getattr(self._update_state, "held", False):
            yield
            return
        self.paths.curated_dir.mkdir(parents=True, exist_ok=True)
        with (self.paths.curated_dir / ".update.lock").open("ab") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise LakehouseBusy("Another lakehouse update is already running. Try again when it finishes.") from exc
            self._update_state.held = True
            try:
                yield
            finally:
                self._update_state.held = False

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
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = self.paths.runs_dir / f"{prefix}_{ts}"
        run_dir.mkdir(parents=True)
        return run_dir

    @staticmethod
    def write_json(data: dict[str, Any], path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, default=str)
        return path

    def read_research_inputs(self) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
        """Read and fingerprint the same open Parquet files used by a research run."""
        tables = {}
        inputs: dict[str, Any] = {}
        paths = {
            "daily_prices": self.daily_prices_path,
            "universe": self.universe_path,
            "pit_sp500_membership": self.pit_membership_path,
            "pit_fundamentals": self.pit_fundamentals_path,
            "risk_free": self.risk_free_path,
            "corporate_exits": self.corporate_exits_path,
        }
        for name, path in paths.items():
            try:
                handle = path.open("rb")
            except FileNotFoundError:
                if name in {"daily_prices", "universe"}:
                    raise
                inputs[name] = {"path": str(path), "present": False}
                continue
            with handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
                handle.seek(0)
                table = pl.read_parquet(handle)
                tables[name] = table
                inputs[name] = {
                    "path": str(path),
                    "present": True,
                    "sha256": digest,
                    "rows": table.height,
                }

        source = Path(__file__).resolve().parent
        code = {str(p.relative_to(source)): file_sha256(p) for p in sorted(source.rglob("*.py"))}
        return tables, {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "git_sha": current_git_sha(source),
            "code_sha256": code,
            "inputs": inputs,
        }

    @staticmethod
    def record_run_features(
        manifest: dict[str, Any], features: pl.DataFrame, key: str = "features"
    ) -> None:
        digest = hashlib.sha256(str(features.schema).encode())
        digest.update(features.hash_rows().to_numpy().tobytes())
        manifest[key] = {
            "source": "computed_in_memory",
            "rows": features.height,
            "sha256_of_polars_row_hashes_and_schema": digest.hexdigest(),
            "polars_version": pl.__version__,
        }

    def duckdb_connection(self) -> duckdb.DuckDBPyConnection:
        """Open an in-memory DuckDB connection with Parquet tables registered as views."""
        con = duckdb.connect(database=":memory:")
        table_map = {
            "universe": self.universe_path,
            "security_master": self.security_master_path,
            "ticker_aliases": self.ticker_aliases_path,
            "pit_sp500_membership": self.pit_membership_path,
            "corporate_exits": self.corporate_exits_path,
            "daily_prices": self.daily_prices_path,
            "risk_free": self.risk_free_path,
            "pit_fundamentals": self.pit_fundamentals_path,
            "equity_features": self.features_path,
        }
        table_map.update(
            (path.stem, path) for path in self.paths.curated_dir.glob("signal_*.parquet")
            if path.stem.isidentifier()
        )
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
