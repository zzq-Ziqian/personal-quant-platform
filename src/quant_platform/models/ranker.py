"""Purged expanding/rolling walk-forward cross-sectional ML ranker with strict candidate/label separation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

from quant_platform.backtest.engine import (
    BacktestResult,
    _monthly_execution_schedule,
    _tradable_bars,
    run_backtest,
)
from quant_platform.config import MLConfig, PlatformConfig

RIDGE_ALPHAS = (10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0, 10000.0)


@dataclass(frozen=True)
class MonthlySample:
    """Strictly separates signal-date prediction candidates from future-realized training labels."""

    signal_date: date
    exec_start: date
    exec_end: date
    # Signal-date candidates (strictly causal <= signal_date; never filtered on future exit bars!)
    candidate_symbols: list[str]
    candidate_X: np.ndarray
    # Training subset (indices into candidate_X with realized forward returns over (exec_start, exec_end])
    labeled_indices: np.ndarray
    labeled_y: np.ndarray


@dataclass(frozen=True)
class MLWalkForwardResult:
    model_type: str
    feature_columns: list[str]
    oos_start_date: date
    oos_end_date: date
    oos_months: int
    total_candidates_scored: int
    missing_oos_predictions: int
    unlabeled_training_candidates: int
    full_oos_backtest: BacktestResult
    holdout_backtest: BacktestResult | None
    feature_weights: pl.DataFrame
    latest_weights: dict[str, float]
    scored_features: pl.DataFrame


def _normalize_target(raw_rets: np.ndarray, target_type: str) -> np.ndarray:
    """Convert raw forward returns into cross-sectionally normalized targets."""
    if len(raw_rets) <= 1:
        return np.zeros_like(raw_rets)
    if target_type == "rank":
        order = np.argsort(raw_rets)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.linspace(-1.0, 1.0, num=len(raw_rets))
        return ranks
    mean = float(np.mean(raw_rets))
    std = float(np.std(raw_rets, ddof=1))
    if std <= 1e-12:
        return np.zeros_like(raw_rets)
    return np.clip((raw_rets - mean) / std, -3.0, 3.0)


def _extract_feature_matrix(day_eq: pl.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Extract float64 feature matrix, imputing missing cross-sectional z-scores with 0.0."""
    cols = []
    for col in feature_cols:
        if col in day_eq.columns:
            arr = day_eq[col].cast(pl.Float64).fill_null(0.0).to_numpy()
            arr = np.where(np.isfinite(arr), arr, 0.0)
        else:
            arr = np.zeros(day_eq.height, dtype=np.float64)
        cols.append(arr)
    return np.column_stack(cols) if cols else np.zeros((day_eq.height, 0), dtype=np.float64)


def _fit_model(X_train: np.ndarray, y_train: np.ndarray, ml_cfg: MLConfig):
    if ml_cfg.model_type == "ridge":
        model = RidgeCV(alphas=RIDGE_ALPHAS, fit_intercept=True)
        model.fit(X_train, y_train)
        return model
    model = HistGradientBoostingRegressor(
        max_depth=3,
        min_samples_leaf=80,
        l2_regularization=10.0,
        learning_rate=0.03,
        max_iter=150,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def _extract_feature_attribution(
    model,
    X_pred: np.ndarray,
    preds: np.ndarray,
    feature_cols: list[str],
    model_type: str,
) -> dict[str, float]:
    """Return learned Ridge coefficients or feature-prediction correlations for tree models."""
    if model_type == "ridge" and hasattr(model, "coef_"):
        return {col: float(w) for col, w in zip(feature_cols, model.coef_, strict=True)}
    out: dict[str, float] = {}
    p_std = float(np.std(preds))
    for i, col in enumerate(feature_cols):
        x_col = X_pred[:, i]
        x_std = float(np.std(x_col))
        if p_std > 1e-12 and x_std > 1e-12:
            out[col] = float(np.corrcoef(x_col, preds)[0, 1])
        else:
            out[col] = 0.0
    return out


def build_monthly_ml_samples(
    features: pl.DataFrame,
    prices: pl.DataFrame,
    cfg: PlatformConfig,
    corporate_exits: pl.DataFrame | None = None,
) -> tuple[list[MonthlySample], list[date]]:
    """Build monthly panels separating causal signal-date candidates from realized forward labels.

    `candidate_symbols` and `candidate_X` include ALL eligible equities on `signal_date`
    regardless of whether the stock later halts or delists before `exec_end`.
    `labeled_indices` and `labeled_y` are used strictly for past training folds (`exec_end <= t`).
    """
    trading_dates = prices.select("date").unique().sort("date")["date"].to_list()

    eq_elig_all = features.filter((pl.col("asset_class") == "equity") & pl.col("is_eligible"))
    min_feat_date = eq_elig_all["date"].min()
    max_feat_date = eq_elig_all["date"].max()
    if min_feat_date is None or max_feat_date is None:
        return [], trading_dates

    bt_end = min(date.fromisoformat(cfg.backtest.end_date), max_feat_date) if cfg.backtest.end_date else None
    if cfg.features.membership_mode == "pit":
        bt_end = min(bt_end, max_feat_date) if bt_end is not None else max_feat_date
    schedule = _monthly_execution_schedule(
        trading_dates, min_feat_date, bt_end, cfg.backtest.execution_lag_days
    )

    if len(schedule) < 2:
        return [], trading_dates

    tradable_prices = _tradable_bars(prices)
    exec_dates = {e for _, e in schedule}
    px_slice = tradable_prices.filter(pl.col("date").is_in(list(exec_dates))).select(
        ["date", "symbol", "adj_close"]
    )
    px_lookup: dict[tuple[date, str], float] = {
        (row[0], str(row[1])): float(row[2]) for row in px_slice.iter_rows()
    }
    last_bar_by_sym: dict[str, tuple[date, float]] = {}
    for r in (
        tradable_prices.sort(["symbol", "date"])
        .group_by("symbol")
        .last()
        .select(["symbol", "date", "adj_close"])
        .iter_rows()
    ):
        last_bar_by_sym[str(r[0])] = (r[1], float(r[2]))

    corp_exit_map: dict[str, tuple[date, float]] = {}
    if corporate_exits is not None and not corporate_exits.is_empty():
        for r in corporate_exits.iter_rows(named=True):
            corp_exit_map[str(r["symbol"])] = (r["exit_date"], float(r["exit_return"]))

    sig_dates_set = {s for s, _ in schedule[:-1]}
    eq_feat = eq_elig_all.filter(pl.col("date").is_in(list(sig_dates_set)))

    feature_cols = cfg.ml.feature_columns
    samples: list[MonthlySample] = []

    for k in range(len(schedule) - 1):
        sig_d, exec_start = schedule[k]
        _, exec_end = schedule[k + 1]

        day_eq = eq_feat.filter(pl.col("date") == sig_d).sort("symbol")
        if day_eq.height < 15:
            continue

        # ALL signal-date eligible equities are prediction candidates (no future-bar filtering!)
        cand_syms = [str(s) for s in day_eq["symbol"].to_list()]
        cand_X = _extract_feature_matrix(day_eq, feature_cols)

        # Compute training labels separately ONLY for candidates with known realized outcomes
        labeled_idx: list[int] = []
        fwd_rets: list[float] = []
        for idx, sym in enumerate(cand_syms):
            p0 = px_lookup.get((exec_start, sym))
            if p0 is None or p0 <= 0:
                continue
            event = corp_exit_map.get(sym)
            last_bar = last_bar_by_sym.get(sym)
            if event is not None and last_bar is not None and last_bar[0] <= event[0]:
                if event[0] <= exec_start:
                    continue
                if event[0] <= exec_end:
                    labeled_idx.append(idx)
                    fwd_rets.append((last_bar[1] / p0) * (1.0 + event[1]) - 1.0)
                    continue

            p1 = px_lookup.get((exec_end, sym))
            if p1 is not None:
                labeled_idx.append(idx)
                fwd_rets.append(p1 / p0 - 1.0)

        y_norm = (
            _normalize_target(np.array(fwd_rets, dtype=np.float64), cfg.ml.target_type)
            if len(labeled_idx) >= 2
            else np.array([], dtype=np.float64)
        )
        samples.append(
            MonthlySample(
                signal_date=sig_d,
                exec_start=exec_start,
                exec_end=exec_end,
                candidate_symbols=cand_syms,
                candidate_X=cand_X,
                labeled_indices=np.array(labeled_idx, dtype=np.int64),
                labeled_y=y_norm,
            )
        )

    return samples, trading_dates


def _apply_ml_scores_to_features(
    features: pl.DataFrame,
    pred_rows: list[dict[str, object]],
    strict_from_date: date | None = None,
) -> tuple[pl.DataFrame, int]:
    """Apply ML predictions to equity composite_score without rule fallback on OOS dates.

    When `strict_from_date` is set, ANY equity row on `date >= strict_from_date` that lacks
    an ML prediction gets `composite_score = None` (never silently falling back to rule scores).
    """
    if not pred_rows:
        return features, 0

    pred_df = pl.DataFrame(
        pred_rows,
        schema={"date": pl.Date, "symbol": pl.String, "ml_score": pl.Float64},
    )
    joined = features.join(pred_df, on=["date", "symbol"], how="left")

    missing_oos = 0
    if strict_from_date is not None:
        oos_dates = pred_df.select("date").unique()["date"].to_list()
        missing_oos = joined.filter(
            (pl.col("asset_class") == "equity")
            & pl.col("is_eligible")
            & pl.col("date").is_in(oos_dates)
            & pl.col("ml_score").is_null()
        ).height
        score_expr = (
            pl.when((pl.col("asset_class") == "equity") & (pl.col("date") >= strict_from_date))
            .then(pl.col("ml_score"))
            .when((pl.col("asset_class") == "equity") & pl.col("ml_score").is_not_null())
            .then(pl.col("ml_score"))
            .otherwise(pl.col("composite_score"))
        )
    else:
        score_expr = (
            pl.when((pl.col("asset_class") == "equity") & pl.col("ml_score").is_not_null())
            .then(pl.col("ml_score"))
            .otherwise(pl.col("composite_score"))
        )

    updated = joined.with_columns(score_expr.alias("composite_score")).drop("ml_score")

    # Recompute cross-sectional & sector ranks using the updated composite_score
    ranked = updated.with_columns(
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
    return ranked, missing_oos


def score_dates_with_ml(
    features: pl.DataFrame,
    prices: pl.DataFrame,
    cfg: PlatformConfig,
    target_dates: list[date],
    corporate_exits: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Train strictly purged ML model as-of each target date and score equities for live signals."""
    samples, _ = build_monthly_ml_samples(features, prices, cfg, corporate_exits=corporate_exits)
    ml_cfg = cfg.ml
    feature_cols = ml_cfg.feature_columns

    pred_rows: list[dict[str, object]] = []
    latest_weights: dict[str, float] = {}

    for tgt_d in sorted(set(target_dates)):
        train_samples = [
            s for s in samples if s.exec_end <= tgt_d and len(s.labeled_indices) >= 15
        ]
        if ml_cfg.max_train_months is not None:
            train_samples = train_samples[-ml_cfg.max_train_months :]
        if len(train_samples) < ml_cfg.min_train_months:
            continue

        X_train = np.vstack([s.candidate_X[s.labeled_indices] for s in train_samples])
        y_train = np.concatenate([s.labeled_y for s in train_samples])
        model = _fit_model(X_train, y_train, ml_cfg)

        day_eq = features.filter(
            (pl.col("date") == tgt_d)
            & (pl.col("asset_class") == "equity")
            & pl.col("is_eligible")
        ).sort("symbol")
        if day_eq.is_empty():
            continue

        X_pred = _extract_feature_matrix(day_eq, feature_cols)
        preds = model.predict(X_pred)
        latest_weights = _extract_feature_attribution(
            model, X_pred, preds, feature_cols, ml_cfg.model_type
        )
        for sym, pred_val in zip(day_eq["symbol"].to_list(), preds, strict=True):
            pred_rows.append({"date": tgt_d, "symbol": str(sym), "ml_score": float(pred_val)})

    if not pred_rows:
        raise ValueError(
            f"Not enough historical training months (need >= {ml_cfg.min_train_months}) "
            f"to generate ML predictions for {target_dates}."
        )

    scored, _ = _apply_ml_scores_to_features(features, pred_rows, strict_from_date=None)
    return scored, latest_weights


def run_walkforward_ml(
    features: pl.DataFrame,
    prices: pl.DataFrame,
    cfg: PlatformConfig,
    risk_free: pl.DataFrame | None = None,
    pit_membership: pl.DataFrame | None = None,
    corporate_exits: pl.DataFrame | None = None,
) -> MLWalkForwardResult:
    """Run purged walk-forward ML training with strict candidate/label separation & no OOS rule fallback."""
    ml_cfg = cfg.ml
    samples, _ = build_monthly_ml_samples(features, prices, cfg, corporate_exits=corporate_exits)
    if len(samples) <= ml_cfg.min_train_months:
        raise ValueError(
            f"Need > {ml_cfg.min_train_months} monthly samples for walk-forward ML "
            f"(found {len(samples)})."
        )

    feature_cols = ml_cfg.feature_columns
    pred_rows: list[dict[str, object]] = []
    weight_history: list[dict[str, float]] = []
    oos_signal_dates: list[date] = []
    unlabeled_in_train = sum(
        len(s.candidate_symbols) - len(s.labeled_indices) for s in samples
    )

    for m_idx, cur in enumerate(samples):
        # Strict purge: train ONLY on prior samples whose target period ended <= cur.signal_date
        train_samples = [
            s
            for s in samples[:m_idx]
            if s.exec_end <= cur.signal_date and len(s.labeled_indices) >= 15
        ]
        if ml_cfg.max_train_months is not None:
            train_samples = train_samples[-ml_cfg.max_train_months :]
        if len(train_samples) < ml_cfg.min_train_months:
            continue

        X_train = np.vstack([s.candidate_X[s.labeled_indices] for s in train_samples])
        y_train = np.concatenate([s.labeled_y for s in train_samples])
        model = _fit_model(X_train, y_train, ml_cfg)

        # Score ALL causal signal-date candidates (independent of future exit-bar availability!)
        preds = model.predict(cur.candidate_X)
        oos_signal_dates.append(cur.signal_date)
        weight_history.append(
            _extract_feature_attribution(model, cur.candidate_X, preds, feature_cols, ml_cfg.model_type)
        )
        for sym, pred_val in zip(cur.candidate_symbols, preds, strict=True):
            pred_rows.append(
                {"date": cur.signal_date, "symbol": sym, "ml_score": float(pred_val)}
            )

    if len(oos_signal_dates) < 2:
        raise ValueError("Walk-forward ML generated fewer than 2 OOS months.")

    # Strict ML-only OOS scoring: NO fallback to rule-based composite_score on >= oos_start_date!
    scored_features, missing_oos = _apply_ml_scores_to_features(
        features,
        pred_rows,
        strict_from_date=oos_signal_dates[0],
    )

    oos_cfg = cfg.model_copy(deep=True)
    oos_cfg.backtest.start_date = oos_signal_dates[0].isoformat()
    full_oos_bt = run_backtest(
        features=scored_features,
        prices=prices,
        cfg=oos_cfg,
        risk_free=risk_free,
        pit_membership=pit_membership,
        corporate_exits=corporate_exits,
    )

    holdout_bt: BacktestResult | None = None
    holdout_start = date.fromisoformat(ml_cfg.holdout_start_date)
    if sum(1 for d in oos_signal_dates if d >= holdout_start) >= 3:
        ho_cfg = cfg.model_copy(deep=True)
        ho_cfg.backtest.start_date = ml_cfg.holdout_start_date
        holdout_bt = run_backtest(
            features=scored_features,
            prices=prices,
            cfg=ho_cfg,
            risk_free=risk_free,
            pit_membership=pit_membership,
            corporate_exits=corporate_exits,
        )

    latest_weights = weight_history[-1]
    w_rows = []
    for col in feature_cols:
        vals = np.array([wh[col] for wh in weight_history], dtype=np.float64)
        w_rows.append(
            {
                "feature": col,
                "latest_weight": float(latest_weights[col]),
                "mean_weight": float(np.mean(vals)),
                "std_weight": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "pct_positive_folds": float(np.mean(vals > 0.0)),
            }
        )
    weights_df = pl.DataFrame(w_rows).sort(pl.col("mean_weight").abs(), descending=True)

    return MLWalkForwardResult(
        model_type=ml_cfg.model_type,
        feature_columns=feature_cols,
        oos_start_date=oos_signal_dates[0],
        oos_end_date=oos_signal_dates[-1],
        oos_months=len(oos_signal_dates),
        total_candidates_scored=len(pred_rows),
        missing_oos_predictions=missing_oos,
        unlabeled_training_candidates=unlabeled_in_train,
        full_oos_backtest=full_oos_bt,
        holdout_backtest=holdout_bt,
        feature_weights=weights_df,
        latest_weights=latest_weights,
        scored_features=scored_features,
    )
