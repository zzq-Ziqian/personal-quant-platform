"""Free SEC EDGAR Form 4 open-market insider buying/selling parser with local cache."""

from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests

from quant_platform.ingest.fundamentals import SECEdgarClient

SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_XML_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}/{doc}"


@dataclass(frozen=True)
class InsiderSummary:
    insider_buyers_90d: int = 0
    insider_buy_usd_90d: float = 0.0
    insider_sellers_90d: int = 0
    insider_sell_usd_90d: float = 0.0
    insider_net_usd_90d: float = 0.0
    insider_signal: str = "NONE"


def parse_form4_xml(xml_text: str) -> tuple[str, list[tuple[str, float]]]:
    """Parse open-market Purchase ('P') and Sale ('S') dollar values from a Form 4 XML document."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return "unknown", []

    owner_el = root.find(".//reportingOwner/reportingOwnerId/rptOwnerName")
    owner = owner_el.text.strip() if (owner_el is not None and owner_el.text) else "unknown"

    txns: list[tuple[str, float]] = []
    for txn in root.findall(".//nonDerivativeTable/nonDerivativeTransaction"):
        code_el = txn.find(".//transactionCoding/transactionCode")
        if code_el is None or not code_el.text:
            continue
        code = code_el.text.strip().upper()
        if code not in ("P", "S"):
            continue

        shares_el = txn.find(".//transactionAmounts/transactionShares/value")
        price_el = txn.find(".//transactionAmounts/transactionPricePerShare/value")
        if shares_el is None or price_el is None or not shares_el.text or not price_el.text:
            continue
        try:
            shares = float(shares_el.text.strip())
            price = float(price_el.text.strip())
        except ValueError:
            continue
        if shares > 0 and price > 0:
            txns.append((code, shares * price))

    return owner, txns


def summarize_insider_transactions(
    parsed_filings: list[tuple[str, list[tuple[str, float]]]],
) -> InsiderSummary:
    """Aggregate open-market buys & sells across Form 4 filings into a crisp signal."""
    buyers: set[str] = set()
    sellers: set[str] = set()
    buy_usd = 0.0
    sell_usd = 0.0

    for owner, txns in parsed_filings:
        for code, usd in txns:
            if code == "P":
                buyers.add(owner)
                buy_usd += usd
            elif code == "S":
                sellers.add(owner)
                sell_usd += usd

    net_usd = buy_usd - sell_usd
    if len(buyers) >= 2 and buy_usd >= 100_000:
        sig = "CLUSTER BUY"
    elif len(buyers) >= 1 and buy_usd >= 250_000:
        sig = "INSIDER BUY"
    elif len(buyers) >= 1 and buy_usd > 0:
        sig = "SMALL BUY"
    elif len(sellers) >= 3 and sell_usd >= 5_000_000 and buy_usd == 0:
        sig = "HEAVY SELL"
    else:
        sig = "NONE"

    return InsiderSummary(
        insider_buyers_90d=len(buyers),
        insider_buy_usd_90d=round(buy_usd, 2),
        insider_sellers_90d=len(sellers),
        insider_sell_usd_90d=round(sell_usd, 2),
        insider_net_usd_90d=round(net_usd, 2),
        insider_signal=sig,
    )


class SECForm4Client:
    """Polite, cache-backed SEC EDGAR Form 4 fetcher (<= 7 req/s, 24h local cache)."""

    def __init__(
        self,
        raw_dir: Path,
        user_agent: str = "PersonalQuantPlatform/0.2.0 (personal-research@localhost)",
        rate_limit_rps: float = 7.0,
        cache_ttl_hours: int = 24,
        lookback_days: int = 90,
        max_filings_per_company: int = 12,
    ) -> None:
        self.edgar_dir = raw_dir / "sec_edgar"
        self.cache_dir = self.edgar_dir / "form4"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.user_agent = user_agent
        self.min_interval = 1.0 / max(rate_limit_rps, 0.5)
        self.cache_ttl_sec = cache_ttl_hours * 3600
        self.lookback_days = lookback_days
        self.max_filings = max_filings_per_company
        self._last_ts = 0.0
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self._ticker_cik_map: dict[str, str] | None = None

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_ts = time.monotonic()

    def _get(self, url: str) -> requests.Response | None:
        self._throttle()
        try:
            resp = self._session.get(url, timeout=15)
            if resp.status_code == 200:
                return resp
            return None
        except requests.RequestException:
            return None

    def resolve_cik(self, symbol: str, known_ciks: dict[str, str]) -> str | None:
        if symbol in known_ciks and known_ciks[symbol]:
            return str(known_ciks[symbol]).zfill(10)
        if self._ticker_cik_map is None:
            client = SECEdgarClient(
                cache_dir=self.edgar_dir,
                user_agent=self.user_agent,
                refresh_days=7,
            )
            self._ticker_cik_map = client.fetch_ticker_cik_map()
        return self._ticker_cik_map.get(symbol)

    def fetch_summary_for_cik(self, cik10: str) -> InsiderSummary:
        cache_path = self.cache_dir / f"CIK{cik10}.json"
        if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) <= self.cache_ttl_sec:
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                return InsiderSummary(**data)
            except (OSError, TypeError, ValueError):
                pass

        resp = self._get(SEC_SUBMISSIONS_URL.format(cik=cik10))
        if resp is None:
            return InsiderSummary()

        try:
            sub: dict[str, Any] = resp.json()
        except ValueError:
            return InsiderSummary()

        recent = sub.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accns = recent.get("accessionNumber", [])
        docs = recent.get("primaryDocument", [])

        cutoff = (date.today() - timedelta(days=self.lookback_days)).isoformat()
        cik_int = int(cik10)
        parsed: list[tuple[str, list[tuple[str, float]]]] = []
        fetched = 0

        for form, fdate, accn, doc in zip(forms, dates, accns, docs, strict=False):
            if fetched >= self.max_filings:
                break
            if str(form).strip() != "4" or str(fdate) < cutoff:
                continue
            # Strip SEC XSLT stylesheet prefix (e.g. "xslF345X05/form4.xml" -> "form4.xml")
            raw_doc = str(doc).split("/")[-1]
            if not raw_doc.lower().endswith(".xml"):
                continue
            accn_nodash = str(accn).replace("-", "")
            xml_resp = self._get(
                SEC_ARCHIVES_XML_URL.format(cik_int=cik_int, accn_nodash=accn_nodash, doc=raw_doc)
            )
            fetched += 1
            if xml_resp is not None:
                parsed.append(parse_form4_xml(xml_resp.text))

        summary = summarize_insider_transactions(parsed)
        cache_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
        return summary

    def fetch_summaries(
        self,
        symbols: list[str],
        known_ciks: dict[str, str],
        etf_symbols: set[str],
    ) -> dict[str, InsiderSummary]:
        out: dict[str, InsiderSummary] = {}
        for sym in symbols:
            if sym in etf_symbols:
                continue
            cik = self.resolve_cik(sym, known_ciks)
            if cik:
                out[sym] = self.fetch_summary_for_cik(cik)
        return out
