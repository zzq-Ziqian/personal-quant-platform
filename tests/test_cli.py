"""Click CLI end-to-end smoke tests using an isolated synthetic lakehouse."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import yaml
from click.testing import CliRunner

from quant_platform.cli import cli
from quant_platform.config import PlatformConfig
from quant_platform.storage import LakehouseStore


def test_cli_pipeline_end_to_end(
    tmp_path: Path,
    synthetic_market: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame],
    test_config: PlatformConfig,
) -> None:
    universe, prices, rf = synthetic_market

    cfg_dict = test_config.model_dump(mode="json")
    cfg_dict["paths"] = {
        "raw_dir": str(tmp_path / "raw"),
        "curated_dir": str(tmp_path / "curated"),
        "features_dir": str(tmp_path / "features"),
        "runs_dir": str(tmp_path / "runs"),
    }
    cfg_path = tmp_path / "test_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    # Seed curated Parquet tables
    cfg = PlatformConfig.model_validate(cfg_dict)
    store = LakehouseStore(cfg.paths)
    store.ensure_dirs()
    store.write_parquet_atomic(universe, store.universe_path)
    store.write_parquet_atomic(prices, store.daily_prices_path)
    store.write_parquet_atomic(rf, store.risk_free_path)

    runner = CliRunner()

    res_feat = runner.invoke(cli, ["--config", str(cfg_path), "build-features"])
    assert res_feat.exit_code == 0, res_feat.output
    assert store.features_path.exists()

    res_sig = runner.invoke(cli, ["--config", str(cfg_path), "signal", "--no-print-report"])
    assert res_sig.exit_code == 0, res_sig.output
    assert "Saved signal artifacts" in res_sig.output

    res_bt = runner.invoke(cli, ["--config", str(cfg_path), "backtest", "--no-print-report"])
    assert res_bt.exit_code == 0, res_bt.output
    assert "Saved backtest artifacts" in res_bt.output

    res_sql = runner.invoke(
        cli,
        [
            "--config",
            str(cfg_path),
            "query",
            "SELECT asset_class, COUNT(DISTINCT symbol) AS n FROM universe GROUP BY asset_class ORDER BY asset_class",
        ],
    )
    assert res_sql.exit_code == 0, res_sql.output
    assert "equity" in res_sql.output
