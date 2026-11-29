"""Vectorized Polars point-in-time momentum, risk, PIT membership, and SEC EDGAR features."""

from __future__ import annotations

import math

import polars as pl

from quant_platform.config import FeaturesConfig
from quant_platform.ingest.membership import KNOWN_TICKER_ALIASES, make_security_id
from quant_platform.storage import LakehouseStore

SQRT_252 = math.sqrt(252.0)

FUNDAMENTAL_VALUE_COLS = (
    "op_profitability",
    "gross_profitability",
    "fcf_to_assets",
    "accruals_quality",
    "rev_growth_yoy",
    "delta_op_profitability",
    "delta_fcf_to_assets",
)


def _clipped_zscore_expr(
    col_name: str,
    clip: float,
    group_cols: list[str],
    negate: bool = False,
    min_group_obs: int = 2,
) -> pl.Expr:
    """Cross-sectional z-score per group_cols, computed strictly over eligible non-null rows."""
    raw = -pl.col(col_name) if negate else pl.col(col_name)
    masked = (
        pl.when(pl.col("is_eligible") & raw.is_not_null() & raw.is_finite())
        .then(raw)
        .otherwise(None)
    )
    count = masked.count().over(group_cols)
    mean = masked.mean().over(group_cols)
    std = masked.std().over(group_cols)
    z = (
        pl.when(masked.is_not_null() & (count >= min_group_obs) & std.is_not_null() & (std > 1e-12))
        .then((masked - mean) / std)
        .otherwise(None)
    )
    return z.clip(-clip, clip)


def _sector_or_market_zscore_expr(
    col_name: str,
    clip: float,
    sector_neutral: bool,
) -> pl.Expr:
    """Compute within-sector z-score with market-wide fallback for tiny sectors (<3 obs)."""
    mkt_z = _clipped_zscore_expr(col_name, clip, group_cols=["date", "asset_class"])
    if not sector_neutral:
        return mkt_z
    sec_z = _clipped_zscore_expr(
        col_name,
        clip,
        group_cols=["date", "asset_class", "gics_sector"],
        min_group_obs=3,
    )
    return pl.coalesce([sec_z, mkt_z])


def _attach_sp500_membership(
    df: pl.DataFrame,
    membership_mode: str,
    pit_membership: pl.DataFrame | None,
) -> pl.DataFrame:
    """Attach boolean `is_sp500_member` strictly according to `current` or `pit` mode."""
    if membership_mode == "pit":
        if pit_membership is None or pit_membership.is_empty():
            raise ValueError(
                "FeaturesConfig.membership_mode='pit' requires pit_sp500_membership.parquet. "
                "Run `pq ingest-membership` first."
            )
        cov_start = pit_membership["coverage_start"].min()
        cov_end = pit_membership["coverage_end"].max()

        # Vectorized interval match: join on security_id then filter effective_start <= date <= effective_end
        eq_keys = df.filter(pl.col("asset_class") == "equity").select(["date", "security_id"]).unique()
        intervals = pit_membership.select(["security_id", "effective_start", "effective_end"])
        matched = (
            eq_keys.join(intervals, on="security_id", how="inner")
            .filter(
                (pl.col("date") >= cov_start)
                & (pl.col("date") <= cov_end)
                & (pl.col("date") >= pl.col("effective_start"))
                & (pl.col("date") <= pl.col("effective_end"))
            )
            .select(["date", "security_id"])
            .unique()
            .with_columns(pl.lit(True).alias("_pit_member"))
        )
        return (
            df.join(matched, on=["date", "security_id"], how="left")
            .with_columns(
                pl.col("_pit_member").fill_null(False).alias("is_sp500_member"),
                pl.lit("pit").alias("membership_mode"),
            )
            .drop("_pit_member")
        )

    # `current` mode: use is_sp500_current if available (excludes non-S&P 500 custom watchlist!)
    if "is_sp500_current" in df.columns:
        return df.with_columns(
            ((pl.col("asset_class") == "equity") & pl.col("is_sp500_current").fill_null(False)).alias(
                "is_sp500_member"
            ),
            pl.lit("current").alias("membership_mode"),
        )
    return df.with_columns(
        (pl.col("asset_class") == "equity").alias("is_sp500_member"),
        pl.lit("current").alias("membership_mode"),
    )


def compute_features(
    prices: pl.DataFrame,
    universe: pl.DataFrame,
    cfg: FeaturesConfig,
    pit_fundamentals: pl.DataFrame | None = None,
    pit_membership: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Compute strictly backward-looking technical, risk, PIT membership, and SEC features.

    All rolling windows, lags, PIT membership checks, and SEC EDGAR as-of joins are
    strictly causal (date t depends only on prices <= t, membership active on t, and
    SEC filings with available_date <= t).
    """
    meta_cols = [
        c
        for c in (
            "security_id",
            "symbol",
            "security_name",
            "gics_sector",
            "gics_sub_industry",
            "asset_class",
            "is_sp500_current",
            "is_sp500_historical",
            "is_custom_watchlist",
        )
        if c in universe.columns
    ]
    meta = universe.select(meta_cols).unique(subset=["symbol"], keep="first")
    if "security_id" not in meta.columns:
        meta = meta.with_columns(
            pl.struct(["asset_class", "symbol"])
            .map_elements(
                lambda r: make_security_id(str(r["asset_class"]), str(r["symbol"])),
                return_dtype=pl.String,
            )
            .alias("security_id")
        )

    price_base = prices.drop("security_id") if "security_id" in prices.columns else prices
    df = (
        price_base.sort(["symbol", "date"])
        .join(meta, on="symbol", how="inner")
        .sort(["symbol", "date"])
    )

    # A recycled ticker's current Yahoo series cannot identify its predecessor's bars.
    for alias in KNOWN_TICKER_ALIASES:
        if alias.reason == "recycled_ticker":
            df = df.filter(~((pl.col("symbol") == alias.alias_symbol) & (pl.col("date") <= alias.effective_end)))

    # Preserve as-traded price for min_price filter (avoids falsely excluding split-adjusted leaders!)
    if "as_traded_close_est" not in df.columns:
        df = df.with_columns(pl.col("close").alias("as_traded_close_est"))

    # 1. Per-symbol strictly backward-looking returns, volatility, trend, and liquidity
    df = df.with_columns(
        (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0).alias(
            "daily_ret"
        ),
        (pl.col("close") * pl.col("volume").cast(pl.Float64)).alias("dollar_volume"),
        pl.int_range(1, pl.len() + 1).over("symbol").alias("history_days"),
    ).with_columns(
        (pl.col("adj_close") / pl.col("adj_close").shift(21).over("symbol") - 1.0).alias(
            "ret_1m"
        ),
        (pl.col("adj_close") / pl.col("adj_close").shift(63).over("symbol") - 1.0).alias(
            "ret_3m"
        ),
        (pl.col("adj_close") / pl.col("adj_close").shift(126).over("symbol") - 1.0).alias(
            "ret_6m"
        ),
        (pl.col("adj_close") / pl.col("adj_close").shift(252).over("symbol") - 1.0).alias(
            "ret_12m"
        ),
        (
            pl.col("adj_close").shift(21).over("symbol")
            / pl.col("adj_close").shift(252).over("symbol")
            - 1.0
        ).alias("mom_12_1"),
        (
            pl.col("adj_close").shift(21).over("symbol")
            / pl.col("adj_close").shift(126).over("symbol")
            - 1.0
        ).alias("mom_6_1"),
        (
            pl.col("daily_ret").rolling_std(window_size=63, min_samples=42).over("symbol")
            * SQRT_252
        ).alias("vol_63d"),
        (
            pl.col("daily_ret").rolling_std(window_size=126, min_samples=84).over("symbol")
            * SQRT_252
        ).alias("vol_126d"),
        pl.col("adj_close")
        .rolling_mean(window_size=50, min_samples=50)
        .over("symbol")
        .alias("sma_50"),
        pl.col("adj_close")
        .rolling_mean(window_size=200, min_samples=200)
        .over("symbol")
        .alias("sma_200"),
        pl.col("adj_close")
        .rolling_max(window_size=252, min_samples=126)
        .over("symbol")
        .alias("high_252d"),
        pl.col("dollar_volume")
        .rolling_mean(window_size=20, min_samples=10)
        .over("symbol")
        .alias("adv_20d"),
    ).with_columns(
        pl.when(pl.col("vol_126d").is_not_null() & (pl.col("vol_126d") > 1e-8))
        .then(pl.col("mom_12_1") / pl.col("vol_126d"))
        .otherwise(None)
        .alias("risk_adj_mom_12_1"),
        pl.when(pl.col("sma_200").is_not_null() & (pl.col("sma_200") > 0))
        .then(pl.col("adj_close") / pl.col("sma_200") - 1.0)
        .otherwise(None)
        .alias("dist_sma_200"),
        (pl.col("adj_close") > pl.col("sma_200")).alias("trend_up"),
        (pl.col("sma_50") > pl.col("sma_200")).alias("golden_cross"),
        pl.when(pl.col("high_252d").is_not_null() & (pl.col("high_252d") > 0))
        .then(pl.col("adj_close") / pl.col("high_252d") - 1.0)
        .otherwise(None)
        .alias("drawdown_252d"),
    )

    # 2. Strict backward point-in-time join of SEC EDGAR fundamentals (available_date <= date)
    if pit_fundamentals is not None and not pit_fundamentals.is_empty():
        fund_cols = [
            "symbol",
            "filed_date",
            "available_date",
            "period_end",
            *FUNDAMENTAL_VALUE_COLS,
        ]
        avail_cols = [c for c in fund_cols if c in pit_fundamentals.columns]
        pit_sorted = (
            pit_fundamentals.select(avail_cols)
            .unique(subset=["symbol", "available_date"], keep="last")
            .sort(["symbol", "available_date"])
        )
        df = (
            df.sort(["date", "symbol"])
            .join_asof(
                pit_sorted.sort(["available_date", "symbol"]),
                left_on="date",
                right_on="available_date",
                by="symbol",
                strategy="backward",
                check_sortedness=False,
            )
            .sort(["symbol", "date"])
        )

        missing_f = [c for c in FUNDAMENTAL_VALUE_COLS if c not in df.columns]
        if missing_f:
            df = df.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in missing_f])

        stale_expr = (
            pl.col("filed_date").is_null()
            | (
                (pl.col("date") - pl.col("filed_date")).dt.total_days()
                > cfg.max_fundamental_staleness_days
            )
        )
        df = df.with_columns(
            [
                pl.when(stale_expr).then(None).otherwise(pl.col(c)).alias(c)
                for c in FUNDAMENTAL_VALUE_COLS
            ]
        )
    else:
        df = df.with_columns(
            [
                pl.lit(None, dtype=pl.Date).alias("filed_date"),
                pl.lit(None, dtype=pl.Date).alias("period_end"),
                *[pl.lit(None, dtype=pl.Float64).alias(c) for c in FUNDAMENTAL_VALUE_COLS],
            ]
        )

    # 3. Attach S&P 500 membership (current or PIT historical) & compute eligibility
    df = _attach_sp500_membership(df, cfg.membership_mode, pit_membership)

    core_ready = (
        (pl.col("history_days") >= cfg.min_history_days)
        & pl.col("mom_12_1").is_not_null()
        & pl.col("vol_126d").is_not_null()
        & (pl.col("vol_126d") > 1e-8)
        & pl.col("risk_adj_mom_12_1").is_not_null()
    )
    # Require is_sp500_member=True for S&P 500 equity eligibility (excludes custom watchlist from S&P 500 pool!)
    equity_ok = (
        (pl.col("asset_class") == "equity")
        & pl.col("is_sp500_member")
        & core_ready
        & (pl.col("as_traded_close_est") >= cfg.min_price)
        & (pl.col("adv_20d") >= cfg.min_adv_20d)
    )
    etf_ok = pl.col("asset_class").is_in(["index_etf", "sector_etf"]) & core_ready

    df = df.with_columns((equity_ok | etf_ok).fill_null(False).alias("is_eligible"))

    # 4. Cross-sectional winsorized z-scores (sector-neutral option for fundamentals)
    clip = cfg.zscore_clip
    mkt_grp = ["date", "asset_class"]

    df = df.with_columns(
        _clipped_zscore_expr("risk_adj_mom_12_1", clip, mkt_grp).alias("z_risk_adj_mom_12_1"),
        _clipped_zscore_expr("mom_12_1", clip, mkt_grp).alias("z_mom_12_1"),
        _clipped_zscore_expr("mom_6_1", clip, mkt_grp).alias("z_mom_6_1"),
        _clipped_zscore_expr("ret_1m", clip, mkt_grp, negate=True).alias("z_rev_1m"),
        _clipped_zscore_expr("vol_126d", clip, mkt_grp, negate=True).alias("z_low_vol_126d"),
        _clipped_zscore_expr("dist_sma_200", clip, mkt_grp).alias("z_dist_sma_200"),
        _clipped_zscore_expr("drawdown_252d", clip, mkt_grp).alias("z_drawdown_252d"),
        _sector_or_market_zscore_expr(
            "op_profitability", clip, cfg.sector_neutral_fundamentals
        ).alias("z_op_profitability"),
        _sector_or_market_zscore_expr(
            "gross_profitability", clip, cfg.sector_neutral_fundamentals
        ).alias("z_gross_profitability"),
        _sector_or_market_zscore_expr(
            "fcf_to_assets", clip, cfg.sector_neutral_fundamentals
        ).alias("z_fcf_to_assets"),
        _sector_or_market_zscore_expr(
            "accruals_quality", clip, cfg.sector_neutral_fundamentals
        ).alias("z_accruals_quality"),
        _sector_or_market_zscore_expr(
            "rev_growth_yoy", clip, cfg.sector_neutral_fundamentals
        ).alias("z_rev_growth_yoy"),
        _sector_or_market_zscore_expr(
            "delta_op_profitability", clip, cfg.sector_neutral_fundamentals
        ).alias("z_delta_op_profitability"),
    )

    q_cols = ["z_op_profitability", "z_fcf_to_assets", "z_accruals_quality"]
    q_num = sum(pl.col(c).fill_null(0.0) for c in q_cols)
    q_den = sum(pl.col(c).is_not_null().cast(pl.Float64) for c in q_cols)

    weight_col_pairs = [
        ("z_risk_adj_mom_12_1", cfg.composite_weights.risk_adj_mom_12_1),
        ("z_mom_12_1", cfg.composite_weights.mom_12_1),
        ("z_low_vol_126d", cfg.composite_weights.low_vol_126d),
        ("z_op_profitability", cfg.composite_weights.op_profitability),
        ("z_fcf_to_assets", cfg.composite_weights.fcf_to_assets),
        ("z_accruals_quality", cfg.composite_weights.accruals_quality),
    ]
    comp_num = sum(
        pl.when(pl.col(c).is_not_null()).then(pl.col(c) * w).otherwise(0.0)
        for c, w in weight_col_pairs
        if w > 0
    )
    comp_den = sum(
        pl.when(pl.col(c).is_not_null()).then(pl.lit(w)).otherwise(0.0)
        for c, w in weight_col_pairs
        if w > 0
    )

    df = df.with_columns(
        pl.when(q_den > 0).then(q_num / q_den).otherwise(None).alias("quality_composite"),
        pl.when(pl.col("is_eligible") & (comp_den > 1e-12))
        .then(comp_num / comp_den)
        .otherwise(None)
        .alias("composite_score"),
        pl.col("is_eligible").cast(pl.Int64).sum().over(["date", "asset_class"]).alias(
            "eligible_count"
        ),
    )

    # 5. Cross-sectional and sector ranks (eligible securities only)
    df = df.with_columns(
        pl.when(pl.col("is_eligible") & pl.col("composite_score").is_not_null())
        .then(
            pl.col("composite_score")
            .rank(method="ordinal", descending=True)
            .over(["date", "asset_class", "is_eligible"])
        )
        .otherwise(None)
        .cast(pl.Int64)
        .alias("score_rank"),
        pl.when(pl.col("is_eligible") & pl.col("composite_score").is_not_null())
        .then(
            pl.col("composite_score")
            .rank(method="ordinal", descending=True)
            .over(["date", "asset_class", "gics_sector", "is_eligible"])
        )
        .otherwise(None)
        .cast(pl.Int64)
        .alias("sector_rank"),
    ).with_columns(
        pl.when(
            pl.col("is_eligible")
            & pl.col("score_rank").is_not_null()
            & (pl.col("eligible_count") > 0)
        )
        .then(
            (pl.col("eligible_count") - pl.col("score_rank") + 1).cast(pl.Float64)
            / pl.col("eligible_count").cast(pl.Float64)
        )
        .otherwise(None)
        .alias("score_pct")
    )

    return df.sort(["date", "asset_class", "symbol"])


def build_features(cfg: FeaturesConfig, store: LakehouseStore) -> pl.DataFrame:
    """Load curated Parquet tables (including PIT fundamentals & membership) and save features."""
    if not store.daily_prices_path.exists():
        raise FileNotFoundError(
            f"Missing {store.daily_prices_path}. Run `pq ingest` first."
        )
    if not store.universe_path.exists():
        raise FileNotFoundError(
            f"Missing {store.universe_path}. Run `pq ingest` first."
        )

    prices = pl.read_parquet(store.daily_prices_path)
    universe = pl.read_parquet(store.universe_path)
    pit_fundamentals = (
        pl.read_parquet(store.pit_fundamentals_path)
        if store.pit_fundamentals_path.exists()
        else None
    )
    pit_membership = (
        pl.read_parquet(store.pit_membership_path)
        if store.pit_membership_path.exists()
        else None
    )
    features = compute_features(
        prices=prices,
        universe=universe,
        cfg=cfg,
        pit_fundamentals=pit_fundamentals,
        pit_membership=pit_membership,
    )
    store.write_parquet_atomic(features, store.features_path)
    return features
