# Personal Quant Platform

A local, Parquet-native quant research and Buy/Sell idea platform for US equities (**S&P 500**) and **Index/Sector ETFs**, using **$0 free data sources**:
- **Prices:** `yfinance` (daily OHLCV + adjusted total return)
- **Universe:** S&P 500 constituents (Wikipedia) + Index/Sector ETFs + custom watchlist tickers
- **Point-in-Time Fundamentals:** **SEC EDGAR XBRL CompanyFacts API** (10-K/10-Q/amendments joined strictly on `filed_date + 1d` with exact `FY + YTD_curr - YTD_prev` TTM calculation)
- **Cash / Risk-Free Benchmark:** **SGOV** + **FRED `DGS3MO`**

Designed for manual investors: it generates reproducible, transparent Buy/Sell ideas and walk-forward factor validation—without executing trades or managing broker state.

> **Full CLI Reference & Metric Glossary:** See [`docs/CLI_GUIDE.md`](docs/CLI_GUIDE.md) for every `pq` command, option, output file, and metric definition.

## Architecture (Local Quant Lakehouse)

```text
data/
  raw/        # Immutable dated source snapshots + gzipped SEC EDGAR CIK cache
  curated/    # Clean Parquet tables:
              #   universe.parquet, daily_prices.parquet, risk_free.parquet, pit_fundamentals.parquet
  features/   # Versioned factor Parquet tables: equity_features.parquet
  runs/       # Reproducible signal memos, CSVs, backtest tearsheets, and config snapshots
```

- **Storage & Query:** Parquet + Polars + DuckDB (`pq query "..."`)
- **CLI:** `click` (`pq`)
- **Configs:**
  - `configs/v1_momentum.yaml` — v1 price & volatility baseline (benchmark)
  - `configs/default.yaml` — v2 multi-factor (Momentum + Low-Vol + SEC EDGAR PIT Quality/Profitability + max 4 stocks/sector cap)
  - `configs/v3_ml_ridge.yaml` — v3 purged expanding-window RidgeCV cross-sectional ranker (13 PIT price + SEC EDGAR features)
  - `configs/v3_ml_hgb.yaml` — v3 purged expanding-window HistGradientBoosting ranker

## Quick Start

```bash
# 1. Install environment
uv sync --extra dev

# 2. Ingest S&P 500 universe, ETFs, daily prices, FRED rates, and SEC EDGAR PIT fundamentals
uv run pq ingest

# Or ingest/refresh SEC EDGAR fundamentals independently (uses local gzip cache):
uv run pq ingest-fundamentals

# 3. Compute point-in-time momentum, risk, SEC quality, and cross-sectional rank features
uv run pq build-features

# 4. Generate latest Buy/Sell ideas for individual S&P 500 stocks & Index/Sector ETFs
uv run pq signal

# 5. Run monthly walk-forward backtest, Rank IC, quintiles, and per-factor diagnostics
uv run pq backtest

# 6. Run purged walk-forward ML (OOS + untouched 2022+ holdout + learned feature weights):
uv run pq -c configs/v3_ml_ridge.yaml ml-backtest

# 7. Generate live Buy/Sell ideas scored by purged walk-forward ML:
uv run pq -c configs/v3_ml_ridge.yaml signal

# 8. Compare rules & ML configs apples-to-apples on a common OOS window:
uv run pq compare configs/v1_momentum.yaml configs/default.yaml configs/v3_ml_ridge.yaml configs/v3_ml_hgb.yaml

# 9. Instant tactical scan across your 29-ticker personal watchlist & held positions (★):
uv run pq watchlist

# 10. On-demand live crash / event triage across S&P 500 + VIX/Credit/Sectors + Form 4 insiders:
uv run pq live
uv run pq live --tickers NVDA,TSM

# 11. Instant single-ticker deep-dive dossier anytime news breaks:
uv run pq analyze NVDA MSFT SPY
```

### Ad-hoc SQL on your Parquet lakehouse (DuckDB)

```bash
uv run pq query "SELECT symbol, gics_sector, ROUND(op_profitability*100,1) AS op_prof_pct, ROUND(fcf_to_assets*100,1) AS fcf_a_pct, score_rank FROM equity_features WHERE date = (SELECT MAX(date) FROM equity_features) AND asset_class = 'equity' AND is_eligible ORDER BY score_rank LIMIT 15"
```

### Adding Custom Tickers Later

Edit `configs/default.yaml` and add symbols under `universe.custom_tickers`, then re-run `uv run pq run-all`.

## Data Caveats (Free Tier)

- **Survivorship bias:** Free Yahoo Finance price history only covers currently listed S&P 500 tickers (delisted historical constituents are absent). Every backtest report therefore benchmarks against the **Equal-Weight S&P 500 Universe** alongside `SPY` and `SGOV` so you can separate genuine ranking alpha from universe survivorship bias.
- **Forward track record:** Every `pq signal` run writes an immutable timestamped snapshot under `data/runs/` so you build a clean, zero-lookahead forward track record from day one.
