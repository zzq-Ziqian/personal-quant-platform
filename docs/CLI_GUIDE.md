# CLI Reference Guide (`pq`)

Complete guide to every `pq` command, what it represents, when to run it, what files it reads/writes, and how to interpret every metric and flag in the reports.

All commands are invoked via `uv run pq [GLOBAL OPTIONS] COMMAND [ARGS]`.

---

## Quick Decision Map — Which Command Should I Run?

| Situation | Command | Typical Runtime |
| :--- | :--- | :--- |
| **Breaking news / market crash / want to check your 29 watchlist names & 7 holdings right now** | `uv run pq watchlist` | ~15–25s (faster after Form 4 cache) |
| **Even faster mid-day check of your watchlist (skip SEC Form 4 refresh)** | `uv run pq watchlist --skip-insiders` | ~10s |
| **Instant deep-dive on 1–5 specific tickers the second news hits** | `uv run pq analyze NVDA AMD TSM SPY` | ~5–8s |
| **Broad S&P 500 crash/event scan to find opportunities outside your watchlist** | `uv run pq live` | ~30–45s |
| **Weekly/periodic refresh of historical prices & SEC EDGAR filings** | `uv run pq ingest && uv run pq build-features` | ~1–2 min (cached EDGAR) |
| **Inspect your Parquet lakehouse with SQL (DuckDB)** | `uv run pq query "SELECT ..."` | <1s |
| **Test if a new factor weight or ML model beats your baseline historically** | `uv run pq compare configs/v1_momentum.yaml configs/default.yaml` | ~5–15s |

---

## Global Options & Config Files

```bash
uv run pq -c <CONFIG_PATH> <COMMAND>
# or
uv run pq --config <CONFIG_PATH> <COMMAND>
```

| Config File | What It Represents |
| :--- | :--- |
| `configs/default.yaml` *(default)* | **v2 Multi-Factor + Personal Watchlist:** 55% Price/Risk + 45% SEC EDGAR PIT Quality (`OpProf`, `FCF/A`, `Accruals`), max 4 stocks/sector cap, plus your 29-ticker `watchlist` and 7 `positions`. |
| `configs/v1_momentum.yaml` | **v1 Pure Momentum Baseline (Current Membership):** Price & volatility only (`risk_adj_mom_12_1`, `mom_12_1`, `low_vol_126d`), no sector cap. |
| `configs/v1_momentum_pit.yaml` | **v1 Pure Momentum (Auditable PIT Historical Membership):** Exact same rules evaluated strictly on `pit_sp500_membership.parquet` (`1996-01-02` to `2026-08-18`). |
| `configs/v3_ml_ridge.yaml` | **v3 Walk-Forward RidgeCV ML Ranker:** Purged expanding-window L2-regularized linear model over 13 PIT price + SEC EDGAR features. |
| `configs/v3_ml_hgb.yaml` | **v3 Walk-Forward HistGradientBoosting Ranker:** Purged expanding-window shallow regularized gradient-boosted trees over 13 PIT features. |

---

## Group 1: On-Demand Live & Event-Driven Commands (Layer 2)

Use these **anytime** (including mid-day during a crash or breaking news) to make tactical manual buy/sell decisions. They combine live intraday price/volume, options chains, analyst estimates, and SEC Form 4 insiders with your local Parquet SEC EDGAR fundamentals.

### 1. `pq watchlist`
Runs a live tactical scan across every ticker in `universe.watchlist` and `universe.positions` (defined in `configs/default.yaml`), split into **Your Current Positions (★)** and **Watchlist Opportunities (Not Held)**.

- **Usage:**
  ```bash
  uv run pq watchlist
  uv run pq watchlist --skip-insiders
  uv run pq watchlist --no-print-report
  ```
- **Options:**
  - `--skip-insiders`: Skip SEC EDGAR Form 4 insider lookup for faster turnaround.
  - `--print-report / --no-print-report`: Print Markdown report to terminal *(default: on)*.
- **Reads:** Live Yahoo quotes/intraday/options/estimates, SEC Form 4 XML (24h local cache), plus local `data/features/equity_features.parquet` & `data/curated/universe.parquet`.
- **Writes:** `data/runs/watchlist_<timestamp>/` (`watchlist_report.md`, `watchlist_dossiers.parquet`, `watchlist_dossiers.csv`, `market_regime.json`).

---

### 2. `pq analyze <TICKERS...>`
Instant deep-dive tactical dossier on **any ticker(s)** you pass on the command line — works for S&P 500 stocks, your watchlist, Index/Sector ETFs, or any public US ticker not yet in your config.

- **Usage:**
  ```bash
  uv run pq analyze NVDA
  uv run pq analyze NVDA AMD TSM SPY
  uv run pq analyze NVDA MSFT --skip-insiders
  ```
- **Options:**
  - `--skip-insiders`: Skip SEC EDGAR Form 4 insider lookup.
  - `--print-report / --no-print-report`: Print Markdown dossier to terminal *(default: on)*.
- **What you get per ticker:**
  - Live market stress header (`VIX`, `VIX/VIX3M`, `HYG-IEF`, 11 sector ETFs).
  - Clear verdict (`BUY (QUALITY DIP)`, `BUY (TREND + FLOW)`, `WATCH DIP`, `WAIT (FALLING ESTIMATES)`, `NEUTRAL / HOLD`, or `SELL / AVOID`).
  - Full metric breakdown: intraday VWAP & RVOL, options ATM IV / IV-to-HV / Put-Call ratios / OTM skew / unusual strike flow, forward P/E & EV/EBITDA, 30D analyst EPS revisions & target upside, next earnings date warning, SEC EDGAR PIT quality, sector momentum, and 90D Form 4 insider activity.
- **Writes:** `data/runs/analyze_<timestamp>/` (`analysis_report.md`, `dossiers.parquet`, `dossiers.csv`, `market_regime.json`).

---

### 3. `pq live`
On-demand **2-stage S&P 500 crash/event scanner** to discover opportunities *beyond* your watchlist:
1. **Stage 1:** Fast batched refresh across all ~500+ S&P 500 equities + `^VIX`/`^VIX3M`/`HYG`/Sector ETFs, joined with local SEC EDGAR quality to shortlist ~30–35 highest-signal candidates.
2. **Stage 2:** Deep concurrent live enrichment (intraday VWAP/RVOL, options chains, analyst estimates, Form 4 insiders) organized into 3 playbooks:
   - **Playbook A:** Quality Dislocation / Crash Dip-Buys
   - **Playbook B:** Trend + Estimate Revisions + Options Flow Leaders
   - **Playbook C:** Live Sell / Avoid Alerts

- **Usage:**
  ```bash
  uv run pq live
  uv run pq live --tickers NVDA,TSM,ANT --top 15
  uv run pq live --shortlist 8 --top 8
  ```
- **Options:**
  - `--tickers TEXT`: Comma-separated extra tickers to force-include in Stage 2 enrichment.
  - `--top INTEGER`: Number of rows shown per playbook *(default: 10)*.
  - `--shortlist INTEGER`: Stage-1 shortlist size per playbook before Stage-2 API calls *(default: 12)*.
  - `--print-report / --no-print-report`: Print Markdown report to terminal *(default: on)*.
- **Writes:** `data/runs/live_scan_<timestamp>/` (`live_report.md`, `enriched_snapshot.parquet`, `dip_buy_ideas.csv`, `momentum_buy_ideas.csv`, `sell_alerts.csv`, `market_regime.json`).

---

## Group 2: Data Lakehouse Ingestion & Feature Pipeline (Layer 1)

Run these periodically (e.g., weekly or whenever you add new tickers to `configs/default.yaml`) to keep your historical Parquet lakehouse and SEC EDGAR fundamentals fresh.

### 4. `pq ingest`
Runs all 4 curated data ingestion stages:
1. S&P 500 constituents (Wikipedia) + Index/Sector ETFs + `SGOV` + `custom_tickers` / `watchlist` / `positions` → `data/curated/universe.parquet`
2. FRED 3-month Treasury yield (`DGS3MO`, no API key) → `data/curated/risk_free.parquet`
3. Daily OHLCV + adjusted total-return prices (`yfinance`) → `data/curated/daily_prices.parquet`
4. Point-in-time SEC EDGAR XBRL 10-K/10-Q fundamentals → `data/curated/pit_fundamentals.parquet`

- **Usage:**
  ```bash
  uv run pq ingest
  uv run pq ingest --skip-fundamentals          # Fast price-only refresh
  uv run pq ingest --skip-prices                # Refresh universe, FRED & EDGAR only
  uv run pq ingest --start 2018-01-01
  ```
- **Options:**
  - `--start TEXT`: Override history start date (`YYYY-MM-DD`, config default: `2015-01-01`).
  - `--end TEXT`: Optional end date (`YYYY-MM-DD`).
  - `--skip-prices`: Skip Yahoo daily price downloads.
  - `--skip-fundamentals`: Skip SEC EDGAR XBRL ingestion.

---

### 4b. `pq ingest-membership`
Downloads and caches the versioned `fja05680/sp500` historical S&P 500 membership seed (`1996-01-02` to `2026-08-18`), records its SHA-256 hash and gap metadata under `data/raw/membership/`, and builds `data/curated/pit_sp500_membership.parquet` + dated `data/curated/ticker_aliases.parquet`.

```bash
uv run pq ingest-membership
uv run pq ingest-membership --refresh-days 0
```

### 4c. `pq data-health`
Audits `universe`, `security_master`, `pit_sp500_membership`, `daily_prices`, and `pit_fundamentals` (zero-bar symbols, stale tickers, duplicates, non-positive prices, extreme jumps, corporate action counts, and monthly PIT price coverage %) and saves `data_health_report.md` + `data_health.json` under `data/runs/health_<timestamp>/`.

```bash
uv run pq data-health
```

### 5. `pq ingest-fundamentals`
Standalone SEC EDGAR XBRL CompanyFacts ingestor. Downloads raw `CIK*.json.gz` into `data/raw/sec_edgar/` (cached for 7 days by default), computes exact point-in-time TTM flows (`FY + YTD_curr - YTD_prev`) and YoY growth using only facts filed on or before each `filed_date`, and enforces a 1-day availability lag (`available_date = filed_date + 1d`).

- **Usage:**
  ```bash
  uv run pq ingest-fundamentals                  # Uses 7-day local gzip cache (~20s)
  uv run pq ingest-fundamentals --refresh-days 0 # Force re-download all CIKs from SEC (~6m)
  ```
- **Options:**
  - `--start TEXT`: Override start date (`YYYY-MM-DD`).
  - `--refresh-days INTEGER`: Re-download raw SEC JSON if older than `N` days (`0` forces fresh download).
- **Writes:** `data/curated/pit_fundamentals.parquet`.

---

### 6. `pq build-features`
Reads curated Parquet tables (`daily_prices`, `universe`, `pit_fundamentals`) and computes all strictly backward-looking technical, risk, and point-in-time SEC fundamental features, cross-sectional winsorized z-scores, composite score, and overall/sector ranks using Polars.

- **Usage:**
  ```bash
  uv run pq build-features
  uv run pq -c configs/v1_momentum.yaml build-features
  ```
- **Writes:** `data/features/equity_features.parquet`.

---

### 7. `pq run-all`
Convenience wrapper that runs `ingest` → `build-features` → `backtest` → `signal` in sequence.

- **Usage:**
  ```bash
  uv run pq run-all
  uv run pq run-all --start 2018-01-01
  ```
- **Options:**
  - `--start TEXT`: Override ingest start date (`YYYY-MM-DD`).

---

## Group 3: Structural Signals, Backtesting, ML & SQL Research

Use these to validate factor ideas historically, compare strategy configs apples-to-apples, or explore your Parquet tables directly with SQL.

### 8. `pq signal`
Generates a structural **Buy / Sell Signal Memo** from `equity_features.parquet` covering:
- Broad Index ETFs (`SPY`, `QQQ`, `IWM`, `DIA`, `VTI`, `VXUS`) — dual momentum vs `SGOV`
- 11 Sector ETFs (`XLK`–`XLC`) — dual momentum vs `SGOV`
- Top-N S&P 500 individual stock Buy ideas (with `NEW`/`CONTINUING`, rank delta vs prior month, sector cap)
- Stocks dropped from prior month's Buy list
- Bottom-N S&P 500 Sell / Avoid ideas

- **Usage:**
  ```bash
  uv run pq signal
  uv run pq signal --as-of 2026-10-30
  uv run pq -c configs/v3_ml_ridge.yaml signal   # Score equities using purged walk-forward ML
  uv run pq signal --use-ml                      # Force ML scoring with default config
  ```
- **Options:**
  - `--as-of TEXT`: Historical evaluation date (`YYYY-MM-DD`). Defaults to latest date in features.
  - `--use-ml / --no-use-ml`: Score equities using purged walk-forward ML (defaults to config `ml.enabled`).
  - `--print-report / --no-print-report`: Print Markdown memo to terminal *(default: on)*.
- **Writes:** `data/runs/signal_<as_of>_<timestamp>/` (`signal_report.md`, CSVs, `config_snapshot.json`).

---

### 9. `pq backtest`
Runs a monthly walk-forward validation (`T+1` execution lag, `10 bps/side` costs, hysteresis band, `SGOV` cash parking) comparing Buy Ideas, Sell Ideas, ETF Dual-Momentum Ideas, Equal-Weight S&P 500 Universe, `SPY`, and `SGOV` — plus **Monthly Rank IC**, **Q1–Q5 Quintile Spreads**, and **Per-Factor Diagnostics**.

- **Usage:**
  ```bash
  uv run pq backtest
  uv run pq -c configs/v1_momentum.yaml backtest
  uv run pq backtest --start 2020-01-01
  ```
- **Options:**
  - `--start TEXT`: Override backtest start date (`YYYY-MM-DD`).
  - `--print-report / --no-print-report`: Print Markdown tearsheet *(default: on)*.
- **Writes:** `data/runs/backtest_<timestamp>/` (`backtest_report.md`, `daily_returns.parquet`, `monthly_ic.csv`, `quintiles.csv`, `factor_diagnostics.csv`, `metrics.json`, `config_snapshot.json`).

---

### 10. `pq ml-backtest`
Runs the **purged walk-forward ML cross-sectional ranker** (`RidgeCV` or `HistGradientBoostingRegressor`), enforcing `exec_end <= signal_date` on every monthly fold, reporting full out-of-sample metrics, rolling out-of-sample holdout (`2022+`) metrics, OOS quintiles, and **learned feature weights across all folds**.

- **Usage:**
  ```bash
  uv run pq -c configs/v3_ml_ridge.yaml ml-backtest
  uv run pq -c configs/v3_ml_hgb.yaml ml-backtest
  uv run pq -c configs/v3_ml_ridge.yaml ml-backtest --model hgb
  ```
- **Options:**
  - `--model [ridge|hgb]`: Override `ml.model_type`.
  - `--print-report / --no-print-report`: Print Markdown report *(default: on)*.
- **Writes:** `data/runs/ml_<model>_<timestamp>/` (`ml_report.md`, `feature_weights.csv`, `oos_daily_returns.parquet`, `oos_monthly_ic.csv`, `oos_quintiles.csv`, `ml_metrics.json`, `config_snapshot.json`).

---

Rule, ML, and signal commands recompute features from the selected configuration and curated inputs.
Their manifests fingerprint the inputs read and the generated feature panel. PIT comparisons use only
completed monthly holding periods within the seed coverage. The equal-weight historical benchmark holds
priced members. Historical sector classifications are incomplete, so the platform uses today's sectors
for current members and a placeholder for former members.

### 11. `pq compare <CONFIG_1> <CONFIG_2> [...]`
Evaluates two or more configs (any mix of rules-based and ML configs) side-by-side on the **exact same curated Parquet tables and aligned OOS date window**.

- **Usage:**
  ```bash
  uv run pq compare configs/v1_momentum.yaml configs/default.yaml
  uv run pq compare configs/v1_momentum.yaml configs/default.yaml configs/v3_ml_ridge.yaml configs/v3_ml_hgb.yaml
  uv run pq compare configs/v1_momentum.yaml configs/v3_ml_ridge.yaml --start 2022-01-01
  ```
- **Options:**
  - `--start TEXT`: Common evaluation start date (`YYYY-MM-DD`). Defaults to the latest OOS start date across the supplied configs.

---

### 12. `pq query "<SQL>"`
Runs ad-hoc **DuckDB SQL** directly against your Parquet lakehouse views (zero-copy Arrow → Polars display).

- **Available Views:**
  - `universe` (`data/curated/universe.parquet`)
  - `daily_prices` (`data/curated/daily_prices.parquet`)
  - `risk_free` (`data/curated/risk_free.parquet`)
  - `pit_fundamentals` (`data/curated/pit_fundamentals.parquet`)
  - `equity_features` (`data/features/equity_features.parquet`)
- **Usage:**
  ```bash
  # Top 15 S&P 500 stocks by composite score today
  uv run pq query "SELECT symbol, gics_sector, ROUND(composite_score, 2) AS score, ROUND(op_profitability*100, 1) AS op_prof_pct FROM equity_features WHERE date = (SELECT MAX(date) FROM equity_features) AND asset_class = 'equity' AND is_eligible ORDER BY score_rank LIMIT 15"

  # Inspect SEC EDGAR PIT filing history for NVDA
  uv run pq query "SELECT filed_date, period_end, ROUND(revenue_ttm/1e9, 1) AS rev_b, ROUND(op_profitability*100, 1) AS op_prof_pct, ROUND(fcf_to_assets*100, 1) AS fcf_a_pct FROM pit_fundamentals WHERE symbol = 'NVDA' ORDER BY filed_date DESC LIMIT 10"
  ```
- **Options:**
  - `--limit INTEGER`: Max rows printed *(default: 50)*.

---

## Glossary of Metrics, Verdicts & Flags

### Tactical Verdicts (`pq watchlist`, `pq live`, `pq analyze`)
- **`BUY (QUALITY DIP)`**: High SEC EDGAR fundamental quality + intact/positive analyst EPS revisions + meaningful short-term pullback/oversold setup (often with elevated volume or options fear).
- **`BUY (TREND + FLOW)`**: Strong 12-1M & sector momentum + above 200d SMA + positive EPS revisions + supportive intraday/options flow.
- **`WATCH DIP`**: Pullback in a decent/good name, but either conviction score is moderate or waiting for stronger dislocation/confirmation.
- **`WAIT (FALLING ESTIMATES)`**: Looks oversold technically, **but** analysts are actively cutting EPS estimates — high falling-knife risk.
- **`NEUTRAL / HOLD`**: Mixed signals; no strong immediate buy or sell edge.
- **`SELL / AVOID`**: Weak fundamental quality, negative EPS revisions, below 200d SMA, and/or heavy put/selling breakdown.

### Key Columns & Signals
- **`★` badge**: Marks tickers listed under `universe.positions` (your current holdings).
- **`VIX / VIX3M`**: Ratio of 30-day VIX to 3-month VIX. Below `0.98` = calm contango; `>= 1.00` = **backwardation (acute market panic/crash)**.
- **`HYG - IEF` (5D)**: High-yield corporate bond ETF minus 7–10Y Treasury ETF over 5 days. Negative spikes indicate credit market stress.
- **`vs VWAP`**: Distance of current price from today's 15-minute volume-weighted average price. Below VWAP = intraday weakness; above = buyers in control.
- **`RSI` (RSI-14)**: 14-day Relative Strength Index (`< 35` = oversold, `> 70` = overbought).
- **`RVOL`**: Relative Volume (intraday pace vs prior sessions, or today's volume vs 20-day average). `> 1.5x` indicates institutional activity or capitulation.
- **`IV/HV`**: Near-term ATM Implied Volatility divided by 63-day realized volatility. `> 1.35x` means options are pricing elevated event/crash fear (often right before earnings or during panics).
- **`P/C Vol`**: Put-to-Call options volume ratio across near-term expirations (`< 0.7` = call-heavy / bullish flow; `> 1.3` = heavy put hedging / fear).
- **`Put Skew`**: OTM Put IV (~7% below spot) minus OTM Call IV (~7% above spot). Spikes (`+8pp` to `+20pp+`) indicate aggressive downside crash protection demand.
- **`30D EPS Rev`**: Net analyst earnings estimate revisions over the past 30 days (`up - down`, shown as `+net (up↑/down↓)`).
- **`Qual z`**: Composite sector-neutral z-score of SEC EDGAR PIT **Operating Profitability**, **FCF / Assets**, and **Accruals Quality** (`> +0.5` = top-tier fundamentals; `< -0.5` = weak fundamentals).
- **`OpProf`**: TTM Operating Income / Total Assets (split-immune profitability).
- **`FCF/A`**: (TTM Operating Cash Flow − |CapEx|) / Total Assets (split-immune cash generation).
- **`Accruals Quality`**: (TTM Operating Cash Flow − TTM Net Income) / Total Assets (high = earnings backed by real cash).
- **`12-1M`**: 12-month total return skipping the most recent month (classic momentum factor).
- **`CLUSTER BUY` / `INSIDER BUY` / `INSIDER SELL`**: 90-day open-market SEC Form 4 activity (`P` and `S` codes only; ignores grants/vesting). `CLUSTER BUY` = 2+ distinct insiders buying `>= $100k` on the open market.
- **`Rank IC` & `IC t-stat`** *(backtests)*: Monthly Spearman rank correlation between factor score at month-end `t` and forward return `[t+1 → next rebalance]`. Measures pure cross-sectional predictive power.

### Public signal data and historical event study

```bash
uv run pq ingest-signal-data
uv run pq ingest-signal-data --source form4 --start-year 2015
uv run pq ingest-signal-data --source alpha --alpha-symbol MSFT
uv run pq signal-study --start 2016-01-01 --holdout-start 2022-01-01
uv run pq query "SELECT * FROM signal_cboe_volatility LIMIT 5"
```

The ingest command saves content-addressed downloads in `data/raw/signal_sources`,
validated research tables as `signal_*.parquet`, and per-source counts, failure
reasons, and raw hashes in `data/runs/signal_data_dq_*`. Form 4 defaults to 2015
through the latest complete quarter. Alpha Vantage uses its IBM demo unless
`ALPHAVANTAGE_API_KEY` is set in the environment. Review the DQ report before
using the samples. A partial refresh that would discard existing keys is rejected
unless the selected tables are explicitly replaced with `--replace`. Sources can
publish successfully yet still be marked
research-only because of publication-time or vintage limitations.

The event study uses historical S&P 500 eligibility, dated ticker mappings,
verified issuer CIK matches, and exact tradable daily prices. Former members
without corroborating identity evidence are excluded. The report tracks former-member
coverage and retains former-member insider events with no sector match as unpaired
outcomes. Form 4 uses a
30-day cluster of two independent buyers and a combined $100,000 on stocks
down at least 5% in a month. Enter after the filing date. Known planned trades
are excluded and unknown plan status is counted. Earnings uses securely dated
filing events and the first reaction close, followed by entry at the next
session's close. The joined financial statements and consensus samples are not
used as announcement-time inputs. The report includes 1-, 5-, and 20-session
net excess returns, same-date/sector insider controls, and Cboe regime slices.
Existing production scores are unaffected by these research commands.

### Decision dashboard and paper journal

Run `uv run pq dashboard` and open `http://127.0.0.1:8765`. The board defaults
to `universe.watchlist`, or NVDA, NIO, and MU when the watchlist is empty.
Use `uv run pq dashboard AAPL MSFT` to open a different set of tickers.
The app reads the local lakehouse and supports up to 250 distinct dashboard
symbols.

- **Decision board** — Search by ticker or company name, sort by the fewest
  checks left, and use **Held only** to review configured positions.
  Compare the quality-dip and structural-trend
  playbooks for stocks. ETFs and unidentified instruments can be logged as
  price observations. Symbols with missing closes stay visible with a
  `WAIT` reason.
  Each card shows its entry checks, holding horizon, invalidation level, and
  source dates. `WAIT` includes a reason for each failed check. Record an
  issuer-published earnings date and its link before enabling a paper entry.
  This is manual verification. The dashboard gates earnings through the session
  after planned entry.
- **Refresh** — **Ingest latest data** downloads daily prices through the last
  completed session for the active ranking universe, benchmarks, and tracked
  tickers. It starts near each ticker’s last stored date with a two-week overlap.
  New tickers need their first backfill. Detected changes to adjusted history
  trigger a backfill for affected tickers. The job updates one canonical price
  table and preserves it when bars are unchanged, then rebuilds features and
  refreshes tactical dossiers. The button shows progress and any missing data.
  Use `pq ingest` to initialize the universe and refresh membership, FRED, or
  SEC fundamentals. **Reload data** rereads local files. The session clock
  includes exchange holidays and shortened sessions.
- **Paper journal** — Save the setup and its original evidence in
  `data/runs/paper_journal.sqlite3`. A WAIT observation tracks the same ticker
  baseline only. A ready idea uses a simulated scheduled closing price or lets
  you record an observed paper fill and optional bid/ask during the intended
  regular session. Outcomes use exact 1-, 5-, and 20-session adjusted closes,
  the configured cost per side, and SPY/sector benchmarks. Missing marks are
  reported. Filter by ticker and outcome horizon to review journal entries,
  including their saved decisions and invalidation levels.
  The outcome view reads the current curated history. Invalidation
  levels are for review and the fixed-horizon results do not simulate stop
  orders. Intraday logging schedules entry for the next session.
- **Portfolio risk** — Enter weights for configured positions in the selected
  sector, other exposure including fund holdings, the sector limit, and a gap-down
  assumption. The proposed-ticker selector includes the entire dashboard list.
  Weight inputs stay in the current browser.
