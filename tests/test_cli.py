"""Click CLI end-to-end smoke tests using an isolated synthetic lakehouse."""

from __future__ import annotations

import json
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
    bt_dir = next(store.paths.runs_dir.glob("backtest_*"))
    first = json.loads((bt_dir / "run_manifest.json").read_text())
    assert "equity_features" not in first["inputs"]
    assert first["features"]["source"] == "computed_in_memory"
    assert first["inputs"]["daily_prices"]["rows"] == prices.height

    # Changing a same-mode feature config must change the feature panel used by signal.
    cfg_dict["features"]["min_price"] = 1_000_000
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
    changed = runner.invoke(cli, ["--config", str(cfg_path), "signal", "--no-print-report"])
    assert changed.exit_code == 0, changed.output
    manifests = [json.loads(p.read_text()) for p in store.paths.runs_dir.glob("signal_*/run_manifest.json")]
    assert any(m["features"]["sha256_of_polars_row_hashes_and_schema"] !=
               first["features"]["sha256_of_polars_row_hashes_and_schema"] for m in manifests)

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
