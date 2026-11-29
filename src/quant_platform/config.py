"""Configuration models and YAML loader for Personal Quant Platform."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class PathsConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    curated_dir: Path = Path("data/curated")
    features_dir: Path = Path("data/features")
    runs_dir: Path = Path("data/runs")

    def resolve_against(self, base_dir: Path) -> PathsConfig:
        def _resolve(p: Path) -> Path:
            return p if p.is_absolute() else (base_dir / p).resolve()

        return PathsConfig(
            raw_dir=_resolve(self.raw_dir),
            curated_dir=_resolve(self.curated_dir),
            features_dir=_resolve(self.features_dir),
            runs_dir=_resolve(self.runs_dir),
        )


class ETFEntry(BaseModel):
    symbol: str
    name: str


class UniverseConfig(BaseModel):
    include_sp500: bool = True
    custom_tickers: list[str] = Field(default_factory=list)
    watchlist: list[str] = Field(default_factory=list)
    positions: list[str] = Field(default_factory=list)
    index_etfs: list[ETFEntry] = Field(default_factory=list)
    sector_etfs: list[ETFEntry] = Field(default_factory=list)
    cash_etf: str = "SGOV"


class IngestConfig(BaseModel):
    start_date: str = "2015-01-01"
    batch_size: int = Field(default=50, ge=1, le=200)
    max_retries: int = Field(default=3, ge=1, le=10)
    min_symbol_coverage_ratio: float = Field(default=0.85, gt=0.0, le=1.0)
    include_historical_sp500_prices: bool = True
    fred_rf_series: str = "DGS3MO"
    edgar_user_agent: str = "PersonalQuantPlatform/0.2.0 (personal-research@localhost)"
    edgar_rate_limit_rps: float = Field(default=7.0, gt=0.0, le=9.5)
    edgar_refresh_days: int = Field(default=7, ge=0)
    pit_membership_url: str = (
        "https://raw.githubusercontent.com/fja05680/sp500/master/"
        "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
    )
    pit_membership_refresh_days: int = Field(default=7, ge=0)


class CompositeWeights(BaseModel):
    risk_adj_mom_12_1: float = 0.50
    mom_12_1: float = 0.30
    low_vol_126d: float = 0.20
    op_profitability: float = 0.0
    fcf_to_assets: float = 0.0
    accruals_quality: float = 0.0

    @model_validator(mode="after")
    def _validate_positive_sum(self) -> CompositeWeights:
        weights = self.as_dict()
        if any(v < 0 for v in weights.values()):
            raise ValueError("Composite weights must be non-negative.")
        if sum(weights.values()) <= 0:
            raise ValueError("Composite weights must sum to a positive number.")
        return self

    def as_dict(self) -> dict[str, float]:
        return {
            "risk_adj_mom_12_1": self.risk_adj_mom_12_1,
            "mom_12_1": self.mom_12_1,
            "low_vol_126d": self.low_vol_126d,
            "op_profitability": self.op_profitability,
            "fcf_to_assets": self.fcf_to_assets,
            "accruals_quality": self.accruals_quality,
        }

    def uses_fundamentals(self) -> bool:
        return (self.op_profitability + self.fcf_to_assets + self.accruals_quality) > 0.0


class FeaturesConfig(BaseModel):
    membership_mode: Literal["current", "pit"] = "current"
    min_price: float = Field(default=5.0, ge=0.0)
    min_adv_20d: float = Field(default=10_000_000.0, ge=0.0)
    min_history_days: int = Field(default=252, ge=22)
    zscore_clip: float = Field(default=3.0, gt=0.0)
    filing_lag_days: int = Field(default=1, ge=0, le=10)
    max_fundamental_staleness_days: int = Field(default=450, ge=90)
    sector_neutral_fundamentals: bool = True
    composite_weights: CompositeWeights = Field(default_factory=CompositeWeights)


class SignalsConfig(BaseModel):
    stock_buy_top_n: int = Field(default=20, ge=1)
    stock_sell_bottom_n: int = Field(default=20, ge=1)
    max_stocks_per_sector: int | None = Field(default=4, ge=1)
    require_uptrend_for_buy: bool = True
    require_downtrend_for_sell: bool = False
    etf_buy_top_fraction: float = Field(default=0.40, gt=0.0, le=1.0)
    etf_require_excess_mom_over_rf: bool = True


class BacktestConfig(BaseModel):
    start_date: str = "2016-06-01"
    end_date: str | None = None
    rebalance_frequency: Literal["monthly"] = "monthly"
    execution_lag_days: int = Field(default=1, ge=1, le=5)
    cost_bps_per_side: float = Field(default=10.0, ge=0.0)
    stock_top_n: int = Field(default=20, ge=1)
    hysteresis_hold_rank: int = Field(default=40, ge=1)
    max_stocks_per_sector: int | None = Field(default=4, ge=1)
    park_unfilled_in_cash: bool = True
    unresolved_exit_return: float = Field(default=0.0, ge=-1.0, le=1.0)
    etf_top_n: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _validate_hysteresis(self) -> BacktestConfig:
        if self.hysteresis_hold_rank < self.stock_top_n:
            raise ValueError("hysteresis_hold_rank must be >= stock_top_n.")
        return self


class MLConfig(BaseModel):
    enabled: bool = False
    model_type: Literal["ridge", "hgb"] = "ridge"
    min_train_months: int = Field(default=36, ge=6)
    max_train_months: int | None = Field(default=None, ge=12)
    target_type: Literal["rank", "zscore"] = "rank"
    holdout_start_date: str = "2022-01-01"
    feature_columns: list[str] = Field(
        default_factory=lambda: [
            "z_risk_adj_mom_12_1",
            "z_mom_12_1",
            "z_mom_6_1",
            "z_rev_1m",
            "z_low_vol_126d",
            "z_dist_sma_200",
            "z_drawdown_252d",
            "z_op_profitability",
            "z_gross_profitability",
            "z_fcf_to_assets",
            "z_accruals_quality",
            "z_rev_growth_yoy",
            "z_delta_op_profitability",
        ]
    )


class PlatformConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    universe: UniverseConfig = Field(default_factory=UniverseConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    signals: SignalsConfig = Field(default_factory=SignalsConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    ml: MLConfig = Field(default_factory=MLConfig)


DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def load_config(config_path: str | Path | None = None) -> PlatformConfig:
    """Load and validate PlatformConfig from YAML, resolving relative paths to repo root."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    cfg = PlatformConfig.model_validate(raw)
    resolved_path = path.resolve()
    base_dir = resolved_path.parent.parent if resolved_path.parent.name == "configs" else Path.cwd()
    cfg.paths = cfg.paths.resolve_against(base_dir)
    return cfg
