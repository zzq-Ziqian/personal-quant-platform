"""Point-in-time SEC EDGAR XBRL fundamentals ingestion and TTM calculation."""

from __future__ import annotations

import gzip
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import requests

from quant_platform.config import IngestConfig
from quant_platform.ingest.universe import normalize_yahoo_symbol
from quant_platform.storage import LakehouseStore

SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
VALID_FORMS = frozenset({"10-K", "10-K/A", "10-Q", "10-Q/A"})

# Prioritized US-GAAP XBRL tags per normalized metric.
FLOW_METRIC_TAGS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueGoodsNet",
        "InterestIncomeOperating",
    ),
    "cost_of_revenue": (
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
        "CostOfGoodsSold",
    ),
    "gross_profit": ("GrossProfit",),
    "operating_income": (
        "OperatingIncomeLoss",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    ),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "operating_cash_flow": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    "capex": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "CapitalExpendituresIncurredButNotYetPaid",
    ),
}

INSTANT_METRIC_TAGS: dict[str, tuple[str, ...]] = {
    "total_assets": ("Assets",),
    "stockholders_equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
}

PIT_FUNDAMENTALS_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "cik": pl.String,
    "filed_date": pl.Date,
    "available_date": pl.Date,
    "period_end": pl.Date,
    "revenue_ttm": pl.Float64,
    "gross_profit_ttm": pl.Float64,
    "operating_income_ttm": pl.Float64,
    "net_income_ttm": pl.Float64,
    "ocf_ttm": pl.Float64,
    "capex_ttm": pl.Float64,
    "fcf_ttm": pl.Float64,
    "total_assets": pl.Float64,
    "stockholders_equity": pl.Float64,
    "op_profitability": pl.Float64,
    "gross_profitability": pl.Float64,
    "fcf_to_assets": pl.Float64,
    "accruals_quality": pl.Float64,
    "rev_growth_yoy": pl.Float64,
    "delta_op_profitability": pl.Float64,
    "delta_fcf_to_assets": pl.Float64,
    "source": pl.String,
    "ingested_at": pl.Datetime("us", "UTC"),
}


@dataclass(frozen=True)
class RawFact:
    metric: str
    start_date: date | None
    end_date: date
    filed_date: date
    value: float
    tag_priority: int
    form: str

    @property
    def duration_days(self) -> int | None:
        if self.start_date is None:
            return None
        return (self.end_date - self.start_date).days


def _parse_iso_date(val: Any) -> date | None:
    if not isinstance(val, str) or len(val) < 10:
        return None
    try:
        return date.fromisoformat(val[:10])
    except ValueError:
        return None


class SECEdgarClient:
    """Rate-limited, cache-backed SEC EDGAR CompanyFacts client."""

    def __init__(
        self,
        cache_dir: Path,
        user_agent: str,
        rate_limit_rps: float = 7.0,
        refresh_days: int = 7,
        max_retries: int = 3,
        timeout: int = 25,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        self.min_interval = 1.0 / max(rate_limit_rps, 0.5)
        self.refresh_days = refresh_days
        self.max_retries = max_retries
        self.timeout = timeout
        self._last_req_ts = 0.0
        self._session = requests.Session()
        self._session.headers.update(self.headers)

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_req_ts = time.monotonic()

    def _get_json(self, url: str) -> dict[str, Any] | None:
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                resp = self._session.get(url, timeout=self.timeout)
                if resp.status_code == 404:
                    return None
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * attempt)
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException:
                if attempt == self.max_retries:
                    return None
                time.sleep(1.5 * attempt)
        return None

    def fetch_ticker_cik_map(self) -> dict[str, str]:
        """Fetch SEC's official ticker -> 10-digit CIK mapping (cached locally)."""
        cache_path = self.cache_dir / "company_tickers.json.gz"
        if self._is_cache_fresh(cache_path):
            with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
                payload = json.load(fh)
        else:
            payload = self._get_json(SEC_TICKERS_URL)
            if payload is None:
                return {}
            with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
                json.dump(payload, fh)

        mapping: dict[str, str] = {}
        for item in payload.values():
            ticker = item.get("ticker")
            cik_num = item.get("cik_str")
            if ticker and cik_num is not None:
                mapping[normalize_yahoo_symbol(str(ticker))] = str(int(cik_num)).zfill(10)
        return mapping

    def _is_cache_fresh(self, path: Path) -> bool:
        if not path.exists():
            return False
        if self.refresh_days <= 0:
            return False
        age_sec = time.time() - path.stat().st_mtime
        return age_sec <= self.refresh_days * 86400

    def fetch_company_facts(self, cik10: str) -> dict[str, Any] | None:
        """Load companyfacts JSON from local gzip cache or download from SEC EDGAR."""
        cache_path = self.cache_dir / f"CIK{cik10}.json.gz"
        if self._is_cache_fresh(cache_path):
            try:
                with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
                    return json.load(fh)
            except (OSError, json.JSONDecodeError):
                pass

        url = SEC_COMPANYFACTS_URL.format(cik=cik10)
        payload = self._get_json(url)
        if payload is None:
            return None

        tmp_path = cache_path.with_suffix(".tmp.gz")
        with gzip.open(tmp_path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)
        tmp_path.replace(cache_path)
        return payload


def extract_facts_from_companyfacts(payload: dict[str, Any]) -> list[RawFact]:
    """Extract normalized 10-K/10-Q US-GAAP facts from a SEC companyfacts JSON blob."""
    us_gaap = payload.get("facts", {}).get("us-gaap", {})
    if not isinstance(us_gaap, dict):
        return []

    extracted: list[RawFact] = []

    def _collect(metric: str, tags: tuple[str, ...], require_start: bool) -> None:
        for prio, tag in enumerate(tags):
            tag_obj = us_gaap.get(tag)
            if not isinstance(tag_obj, dict):
                continue
            usd_entries = tag_obj.get("units", {}).get("USD", [])
            if not isinstance(usd_entries, list):
                continue
            for item in usd_entries:
                form = str(item.get("form", "")).strip()
                if form not in VALID_FORMS:
                    continue
                val = item.get("val")
                if not isinstance(val, (int, float)):
                    continue
                end_d = _parse_iso_date(item.get("end"))
                filed_d = _parse_iso_date(item.get("filed"))
                if end_d is None or filed_d is None:
                    continue
                start_d = _parse_iso_date(item.get("start"))
                if require_start:
                    if start_d is None or end_d <= start_d:
                        continue
                else:
                    # Balance sheet snapshots have no start date
                    if start_d is not None:
                        continue
                extracted.append(
                    RawFact(
                        metric=metric,
                        start_date=start_d,
                        end_date=end_d,
                        filed_date=filed_d,
                        value=float(val),
                        tag_priority=prio,
                        form=form,
                    )
                )

    for metric, tags in FLOW_METRIC_TAGS.items():
        _collect(metric, tags, require_start=True)
    for metric, tags in INSTANT_METRIC_TAGS.items():
        _collect(metric, tags, require_start=False)

    return extracted


def _resolve_instant_as_of(facts: list[RawFact], as_of_filed: date) -> tuple[float | None, date | None]:
    """Pick the most recent period_end instant fact known on or before `as_of_filed`."""
    best_by_end: dict[date, RawFact] = {}
    for f in facts:
        if f.filed_date > as_of_filed or f.end_date > as_of_filed:
            continue
        prev = best_by_end.get(f.end_date)
        # Prefer latest filing (captures amendments <= as_of_filed), break ties by tag priority
        if prev is None or (f.filed_date, -f.tag_priority) > (prev.filed_date, -prev.tag_priority):
            best_by_end[f.end_date] = f

    if not best_by_end:
        return None, None
    latest_end = max(best_by_end)
    return best_by_end[latest_end].value, latest_end


def _resolve_flow_ttm_as_of(facts: list[RawFact], as_of_filed: date) -> tuple[float | None, date | None]:
    """Compute strictly point-in-time TTM on `as_of_filed` using FY + YTD_curr - YTD_prev."""
    # Deduplicate by (start_date, end_date), keeping latest amendment <= as_of_filed then tag priority
    best_by_period: dict[tuple[date, date], RawFact] = {}
    for f in facts:
        if f.filed_date > as_of_filed or f.start_date is None or f.end_date > as_of_filed:
            continue
        key = (f.start_date, f.end_date)
        prev = best_by_period.get(key)
        if prev is None or (f.filed_date, -f.tag_priority) > (prev.filed_date, -prev.tag_priority):
            best_by_period[key] = f

    if not best_by_period:
        return None, None

    annuals = [
        f
        for f in best_by_period.values()
        if f.duration_days is not None and 330 <= f.duration_days <= 385
    ]
    if not annuals:
        return None, None

    # Most recent completed fiscal year known on or before as_of_filed
    fy = max(annuals, key=lambda f: f.end_date)

    # Check for newer YTD interim period (Q1 ~90d, 6M ~180d, 9M ~270d) starting right after fy.end_date
    ytd_candidates = [
        f
        for f in best_by_period.values()
        if f.start_date is not None
        and f.end_date > fy.end_date
        and -7 <= (f.start_date - fy.end_date).days <= 15
        and f.duration_days is not None
        and 70 <= f.duration_days <= 300
    ]
    if not ytd_candidates:
        return fy.value, fy.end_date

    ytd_curr = max(ytd_candidates, key=lambda f: f.end_date)
    curr_dur = ytd_curr.duration_days or 0
    target_prev_end = ytd_curr.end_date - timedelta(days=365)

    # Locate matching prior-year YTD known as of `as_of_filed`
    prior_ytd_matches = [
        f
        for f in best_by_period.values()
        if f.duration_days is not None
        and abs(f.duration_days - curr_dur) <= 15
        and abs((f.end_date - target_prev_end).days) <= 20
    ]
    if not prior_ytd_matches:
        # Never extrapolate or look ahead; fall back to latest known FY
        return fy.value, fy.end_date

    ytd_prev = min(
        prior_ytd_matches,
        key=lambda f: (abs((f.end_date - target_prev_end).days), abs((f.duration_days or 0) - curr_dur)),
    )
    return fy.value + ytd_curr.value - ytd_prev.value, ytd_curr.end_date


def build_pit_series_for_company(
    symbol: str,
    cik10: str,
    facts: list[RawFact],
    min_filed_date: date,
    filing_lag_days: int = 1,
    ingested_at: datetime | None = None,
) -> list[dict[str, Any]]:
    """Build chronological point-in-time fundamental snapshots for a single company."""
    if not facts:
        return []

    by_metric: dict[str, list[RawFact]] = {}
    filing_dates_set: set[date] = set()
    for f in facts:
        by_metric.setdefault(f.metric, []).append(f)
        if f.filed_date >= min_filed_date:
            filing_dates_set.add(f.filed_date)

    # Also seed one snapshot right before min_filed_date if earlier filings exist
    earlier_dates = [f.filed_date for f in facts if f.filed_date < min_filed_date]
    if earlier_dates:
        filing_dates_set.add(max(earlier_dates))

    ts = ingested_at or datetime.now(UTC)
    rows: list[dict[str, Any]] = []

    for filed_d in sorted(filing_dates_set):
        rev, rev_end = _resolve_flow_ttm_as_of(by_metric.get("revenue", []), filed_d)
        cor, _ = _resolve_flow_ttm_as_of(by_metric.get("cost_of_revenue", []), filed_d)
        gp, gp_end = _resolve_flow_ttm_as_of(by_metric.get("gross_profit", []), filed_d)
        if gp is None and rev is not None and cor is not None:
            gp = rev - cor

        op_inc, op_end = _resolve_flow_ttm_as_of(by_metric.get("operating_income", []), filed_d)
        net_inc, ni_end = _resolve_flow_ttm_as_of(by_metric.get("net_income", []), filed_d)
        ocf, ocf_end = _resolve_flow_ttm_as_of(by_metric.get("operating_cash_flow", []), filed_d)
        capex, _ = _resolve_flow_ttm_as_of(by_metric.get("capex", []), filed_d)
        assets, a_end = _resolve_instant_as_of(by_metric.get("total_assets", []), filed_d)
        equity, _ = _resolve_instant_as_of(by_metric.get("stockholders_equity", []), filed_d)

        if assets is None or assets <= 0:
            continue

        fcf = (ocf - abs(capex)) if (ocf is not None and capex is not None) else None
        op_prof = (op_inc / assets) if op_inc is not None else None
        gross_prof = (gp / assets) if gp is not None else None
        fcf_to_assets = (fcf / assets) if fcf is not None else None
        accruals_q = (
            (ocf - net_inc) / assets if (ocf is not None and net_inc is not None) else None
        )

        ends = [d for d in (a_end, op_end, ocf_end, ni_end, rev_end, gp_end) if d is not None]
        period_end = max(ends) if ends else filed_d

        # Strictly backward-looking YoY fundamental growth & margin change vs ~1yr-ago PIT snapshot
        prior_candidates = [
            prev
            for prev in rows
            if 300 <= (filed_d - prev["filed_date"]).days <= 450
        ]
        prior_1y = (
            min(prior_candidates, key=lambda p: abs((filed_d - p["filed_date"]).days - 365))
            if prior_candidates
            else None
        )

        rev_growth_yoy: float | None = None
        delta_op_prof: float | None = None
        delta_fcf_a: float | None = None
        if prior_1y is not None:
            prev_rev = prior_1y.get("revenue_ttm")
            if rev is not None and prev_rev is not None and prev_rev > 1e5:
                raw_g = (rev / prev_rev) - 1.0
                rev_growth_yoy = max(-1.0, min(3.0, raw_g))
            prev_op = prior_1y.get("op_profitability")
            if op_prof is not None and prev_op is not None:
                delta_op_prof = op_prof - prev_op
            prev_fcf = prior_1y.get("fcf_to_assets")
            if fcf_to_assets is not None and prev_fcf is not None:
                delta_fcf_a = fcf_to_assets - prev_fcf

        rows.append(
            {
                "symbol": symbol,
                "cik": cik10,
                "filed_date": filed_d,
                "available_date": filed_d + timedelta(days=filing_lag_days),
                "period_end": period_end,
                "revenue_ttm": rev,
                "gross_profit_ttm": gp,
                "operating_income_ttm": op_inc,
                "net_income_ttm": net_inc,
                "ocf_ttm": ocf,
                "capex_ttm": capex,
                "fcf_ttm": fcf,
                "total_assets": assets,
                "stockholders_equity": equity,
                "op_profitability": op_prof,
                "gross_profitability": gross_prof,
                "fcf_to_assets": fcf_to_assets,
                "accruals_quality": accruals_q,
                "rev_growth_yoy": rev_growth_yoy,
                "delta_op_profitability": delta_op_prof,
                "delta_fcf_to_assets": delta_fcf_a,
                "source": "sec_edgar_xbrl",
                "ingested_at": ts,
            }
        )

    return rows


def ingest_fundamentals(
    universe: pl.DataFrame,
    cfg: IngestConfig,
    store: LakehouseStore,
    filing_lag_days: int = 1,
    start_date: str | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> pl.DataFrame:
    """Ingest SEC EDGAR XBRL facts for all equities in universe -> pit_fundamentals.parquet."""
    eq_df = universe.filter(pl.col("asset_class") == "equity").select(["symbol", "cik"]).unique()
    if eq_df.is_empty():
        raise ValueError("No equity symbols in universe to ingest fundamentals for.")

    client = SECEdgarClient(
        cache_dir=store.paths.raw_dir / "sec_edgar",
        user_agent=cfg.edgar_user_agent,
        rate_limit_rps=cfg.edgar_rate_limit_rps,
        refresh_days=cfg.edgar_refresh_days,
        max_retries=cfg.max_retries,
    )

    # Resolve missing CIKs (e.g. custom_tickers) via SEC official company_tickers.json
    missing_ciks = eq_df.filter(pl.col("cik").is_null() | (pl.col("cik") == ""))
    ticker_cik_fallback = client.fetch_ticker_cik_map() if not missing_ciks.is_empty() else {}

    min_filed = date.fromisoformat(start_date or cfg.start_date) - timedelta(days=365)
    ingested_at = datetime.now(UTC)

    all_rows: list[dict[str, Any]] = []
    targets = eq_df.sort("symbol").iter_rows(named=True)
    total = eq_df.height

    for idx, row in enumerate(targets, start=1):
        sym = str(row["symbol"])
        cik = row["cik"] or ticker_cik_fallback.get(sym)
        if cik:
            cik10 = str(cik).strip().zfill(10)
            payload = client.fetch_company_facts(cik10)
            if payload is not None:
                facts = extract_facts_from_companyfacts(payload)
                company_rows = build_pit_series_for_company(
                    symbol=sym,
                    cik10=cik10,
                    facts=facts,
                    min_filed_date=min_filed,
                    filing_lag_days=filing_lag_days,
                    ingested_at=ingested_at,
                )
                all_rows.extend(company_rows)

        if progress_cb is not None and (idx % 50 == 0 or idx == total):
            progress_cb(idx, total)

    if not all_rows:
        raise RuntimeError("SEC EDGAR ingestion produced 0 fundamental rows.")

    pit_df = (
        pl.DataFrame(all_rows, schema=PIT_FUNDAMENTALS_SCHEMA)
        .unique(subset=["symbol", "available_date"], keep="last")
        .sort(["symbol", "available_date"])
    )
    store.write_parquet_atomic(pit_df, store.pit_fundamentals_path)
    return pit_df
