"""Download and audit public datasets for point-in-time signal research."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin
from zipfile import BadZipFile, ZipFile
from zoneinfo import ZoneInfo

import polars as pl
import requests
from lxml import html
from lxml.etree import LxmlError

from quant_platform.storage import LakehouseStore, file_sha256

TABLES = {
    "form4": "signal_form4",
    "earnings": "signal_earnings_events",
    "alpha": "signal_alpha_earnings",
    "cboe": "signal_cboe_volatility",
    "ofr": "signal_ofr_stress",
    "finra": "signal_finra_short_interest",
    "eia": "signal_eia_crude",
    "french": "signal_french_factors",
    "tsmc": "signal_tsmc_revenue",
    "sec_issuers": "signal_sec_issuers",
}


class PublicDownloads:
    """Content-addressed responses and replayable URL receipts, with bounded SEC requests."""

    def __init__(self, raw_dir: Path, user_agent: str, refresh: bool = False) -> None:
        self.root = raw_dir / "signal_sources"
        self.root.mkdir(parents=True, exist_ok=True)
        self.refresh = refresh
        self.session = requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self.sources: list[dict] = []
        self._last_sec_request = 0.0

    def fetch(
        self, url: str, *, params: dict | None = None, cache_days: float = 1,
        validate: Callable[[Path], None] | None = None,
    ) -> Path:
        # Parameter values can include API keys. Use a hash for the cache key and omit them from receipts.
        key = hashlib.sha256(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
        receipt = self.root / f"{key}.json"
        if not self.refresh and receipt.exists() and time.time() - receipt.stat().st_mtime < cache_days * 86400:
            item = json.loads(receipt.read_text())
            path = self.root / item["sha256"]
            if path.exists() and file_sha256(path) == item["sha256"]:
                try:
                    if validate is not None:
                        validate(path)
                except ValueError:
                    receipt.unlink(missing_ok=True)
                else:
                    self.sources.append(item)
                    return path

        fd, temp = tempfile.mkstemp(dir=self.root)
        try:
            with os.fdopen(fd, "wb") as output:
                if url.startswith(("https://www.sec.gov/", "https://data.sec.gov/")):
                    time.sleep(max(0, 0.25 - (time.monotonic() - self._last_sec_request)))
                    self._last_sec_request = time.monotonic()
                try:
                    with self.session.get(url, params=params, timeout=(10, 45), stream=True) as response:
                        if response.status_code != 200:
                            raise ValueError(f"HTTP {response.status_code} from {url}")
                        for chunk in response.iter_content(chunk_size=1 << 20):
                            output.write(chunk)
                except requests.RequestException as exc:
                    raise ValueError(f"{type(exc).__name__} fetching {url}") from None
            if validate is not None:
                validate(Path(temp))
            digest = file_sha256(Path(temp))
            path = self.root / digest
            os.replace(temp, path)
        finally:
            Path(temp).unlink(missing_ok=True)

        item = {
            "url": url,
            "sha256": digest,
            "bytes": path.stat().st_size,
            "downloaded_at": datetime.now(UTC).isoformat(),
        }
        LakehouseStore.write_json(item, receipt)
        self.sources.append(item)
        return path


def previous_quarters(start_year: int, today: date) -> list[tuple[int, int]]:
    return [
        (year, quarter)
        for year in range(start_year, today.year + 1)
        for quarter in range(1, 5)
        if year < today.year or quarter < (today.month - 1) // 3 + 1
    ]


def load_form4_archive(path: Path) -> tuple[pl.DataFrame, dict]:
    """Keep original nonderivative Form 4 P/S transactions, with one owner where unambiguous."""
    with ZipFile(path) as archive:
        def read(name: str) -> pl.DataFrame:
            with archive.open(f"{name}.tsv") as stream:
                return pl.read_csv(stream, separator="\t", infer_schema=False, quote_char=None, encoding="utf8-lossy")

        submissions = read("SUBMISSION")
        owners = read("REPORTINGOWNER")
        transactions = read("NONDERIV_TRANS")

    planned = pl.col("AFF10B5ONE").str.to_uppercase() if "AFF10B5ONE" in submissions.columns else pl.lit(None)
    filings = submissions.filter(pl.col("DOCUMENT_TYPE") == "4").select(
        pl.col("ACCESSION_NUMBER").alias("accession"),
        pl.col("ISSUERCIK").str.pad_start(10, "0").alias("issuer_cik"),
        pl.col("ISSUERTRADINGSYMBOL").str.to_uppercase().str.strip_chars()
        .str.replace_all(r"\.", "-").alias("symbol"),
        pl.col("FILING_DATE").str.to_date("%d-%b-%Y", strict=False).alias("available_date"),
        pl.when(planned.is_in(["Y", "1", "TRUE"])).then(pl.lit(True))
        .when(planned.is_in(["N", "0", "FALSE"])).then(pl.lit(False))
        .otherwise(None).cast(pl.Boolean).alias("planned_10b5_1"),
    )
    owner_info = (
        owners.group_by("ACCESSION_NUMBER")
        .agg(
            pl.col("RPTOWNERCIK").drop_nulls().n_unique().alias("owner_count"),
            pl.col("RPTOWNERCIK").drop_nulls().first().alias("owner_cik"),
            pl.col("RPTOWNER_RELATIONSHIP").drop_nulls().first().alias("owner_role"),
        )
        .with_columns(pl.when(pl.col("owner_count") == 1).then(pl.col("owner_cik")).alias("owner_cik"))
        .rename({"ACCESSION_NUMBER": "accession"})
    )
    events = transactions.filter(pl.col("TRANS_CODE").is_in(["P", "S"])).select(
        pl.col("ACCESSION_NUMBER").alias("accession"),
        pl.col("NONDERIV_TRANS_SK").alias("transaction_id"),
        pl.col("SECURITY_TITLE").alias("security_title"),
        pl.col("TRANS_DATE").str.to_date("%d-%b-%Y", strict=False).alias("transaction_date"),
        pl.col("TRANS_CODE").alias("code"),
        pl.col("TRANS_SHARES").cast(pl.Float64, strict=False).alias("shares"),
        pl.col("TRANS_PRICEPERSHARE").cast(pl.Float64, strict=False).alias("price"),
        pl.col("SHRS_OWND_FOLWNG_TRANS").cast(pl.Float64, strict=False).alias("shares_after"),
        pl.col("EQUITY_SWAP_INVOLVED").is_in(["Y", "1", "TRUE"]).fill_null(False).alias("swap"),
    ).join(filings, on="accession", how="inner", validate="m:1").join(
        owner_info, on="accession", how="left", validate="m:1"
    ).with_columns((pl.col("shares") * pl.col("price")).alias("notional"))
    valid = events.filter(
        pl.col("issuer_cik").str.contains(r"^\d{10}$")
        & pl.col("symbol").is_not_null()
        & (pl.col("symbol") != "")
        & pl.col("transaction_id").is_not_null()
        & (pl.col("available_date") >= pl.col("transaction_date"))
        & pl.col("notional").is_finite()
        & (pl.col("price") > 0)
        & (pl.col("shares") > 0)
        & ~pl.col("swap")
    )
    return valid, {
        "original_form4_ps_rows": events.height,
        "quarantined_rows": events.height - valid.height,
        "source_amendments": submissions.filter(pl.col("DOCUMENT_TYPE") == "4/A").height,
        "unknown_plan_status": valid["planned_10b5_1"].null_count(),
        "ambiguous_owner_rows": valid["owner_cik"].null_count(),
    }


def fetch_form4(client: PublicDownloads, start_year: int, today: date) -> tuple[pl.DataFrame, dict]:
    frames = []
    counts: dict[str, int] = {}
    gaps = []
    for year, quarter in previous_quarters(start_year, today):
        label = f"{year}q{quarter}"
        sections = ("datastandardsinnovation", "structureddata") if year >= 2026 else (
            "structureddata", "datastandardsinnovation"
        )
        path = None
        for section in sections:
            try:
                path = client.fetch(
                    f"https://www.sec.gov/files/{section}/data/insider-transactions-data-sets/{label}_form345.zip",
                    cache_days=90,
                )
                break
            except ValueError as exc:
                error = str(exc)
        if path is None:
            gaps.append(f"{label}: {error}")
            continue
        frame, metrics = load_form4_archive(path)
        if frame.is_empty():
            gaps.append(f"{label}: empty after validation")
            continue
        in_quarter = frame.filter(
            (pl.col("available_date").dt.year() == year) & (pl.col("available_date").dt.quarter() == quarter)
        ).height
        if in_quarter < 0.95 * frame.height:
            gaps.append(f"{label}: unexpected filing-date distribution")
            continue
        frames.append(frame.with_columns(pl.lit(label).alias("archive_quarter")))
        for name, count in metrics.items():
            counts[name] = counts.get(name, 0) + count
    if not frames:
        raise ValueError("No SEC archives passed validation. " + " | ".join(gaps))
    combined = pl.concat(frames)
    keys = ["accession", "transaction_id"]
    # Drop exact repeats; an accession/key with two distinct payloads is not safe to replay.
    unique = combined.unique(subset=[c for c in combined.columns if c != "archive_quarter"])
    conflicts = unique.group_by(keys).len().filter(pl.col("len") > 1)
    result = unique.join(conflicts.select(keys), on=keys, how="anti")
    return result, {
        **counts,
        "quarters": len(frames),
        "archive_gaps": gaps,
        "overlap_repeats": combined.height - unique.height,
        "conflicting_keys_quarantined": conflicts.height,
    }


HF_EARNINGS = "https://huggingface.co/datasets/ZipLime/earnings-calendar"
# Pin the open Apache-2.0 release whose timing and identity fields were reviewed.
EARNINGS_REVISION = "11b9162310c1ccd34ba5694c16ec15576f71c402"


def fetch_earnings(client: PublicDownloads) -> tuple[pl.DataFrame, dict]:
    ann = pl.read_parquet(client.fetch(
        f"{HF_EARNINGS}/resolve/{EARNINGS_REVISION}/data/announcements/part-00000.parquet", cache_days=3650
    ))
    statements = pl.read_parquet(client.fetch(
        f"{HF_EARNINGS}/resolve/{EARNINGS_REVISION}/data/earnings/part-00000.parquet", cache_days=3650
    ), columns=["announced_at", "statement_accepted_at", "eps_diluted"])
    before_figures = statements.filter(
        pl.col("eps_diluted").is_not_null() & (pl.col("statement_accepted_at") > pl.col("announced_at"))
    ).height
    usable = ann.filter(
        (pl.col("form") == "8-K")
        & (pl.col("acceptance_source") == "filing_header")
        & (pl.col("ticker_confidence") == "as_of")
        & pl.col("ticker").is_not_null()
        & pl.col("cik").str.contains(r"^\d{10}$")
        & pl.col("accession_number").str.contains(r"^\d{10}-\d{2}-\d{6}$")
        & (pl.col("announced_at").dt.convert_time_zone("America/New_York").dt.date() == pl.col("announced_date_et"))
        & (pl.col("first_tradeable_session") >= pl.col("announced_date_et"))
        & pl.col("session").is_in(["pre_market", "market_hours", "after_close", "non_session"])
        & (~pl.col("session").is_in(["after_close", "non_session"])
           | (pl.col("first_tradeable_session") > pl.col("announced_date_et")))
    ).select(
        pl.col("cik").alias("issuer_cik"),
        pl.col("ticker").str.to_uppercase().str.replace_all(r"\.", "-").alias("symbol"),
        pl.col("accession_number").alias("accession"),
        "announced_at",
        pl.col("announced_date_et").alias("available_date"),
        "session",
        "first_tradeable_session",
    )
    conflicts = usable.group_by("accession").len().filter(pl.col("len") > 1)
    result = usable.join(conflicts.select("accession"), on="accession", how="anti")

    matches = 0
    checked = []
    for symbol in ("AAPL", "MSFT", "AMZN"):
        sample = result.filter(
            (pl.col("symbol") == symbol) & (pl.col("available_date") < date(2026, 1, 1))
        ).sort("available_date").tail(1)
        if sample.is_empty():
            continue
        row = sample.row(0, named=True)
        accession = row["accession"]
        filer = int(row["issuer_cik"])
        directory = accession.replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{filer}/{directory}/{accession}.hdr.sgml"
        try:
            doc = client.fetch(url, cache_days=3650).read_bytes()
        except ValueError as exc:
            checked.append({"symbol": symbol, "accession": accession, "result": str(exc)})
            continue
        header_match = re.search(rb"<ACCEPTANCE-DATETIME>(\d{14})", doc)
        observed = row["announced_at"].astimezone(ZoneInfo("America/New_York")).strftime("%Y%m%d%H%M%S")
        match = header_match is not None and header_match[1].decode() == observed
        matches += int(match)
        checked.append({"symbol": symbol, "accession": accession, "result": "match" if match else "mismatch"})
    if matches != 3:
        raise ValueError(f"SEC timestamp cross-check failed: {checked}")

    return result, {
        "revision": EARNINGS_REVISION, "input_rows": ann.height,
        "quarantined_rows": ann.height - result.height,
        "duplicate_accessions": conflicts.height,
        "later_statement_eps_rows_excluded": before_figures,
        "sec_timestamp_matches": matches, "sec_cross_checks": checked,
    }


def _validate_alpha_payload(path: Path) -> None:
    payload = json.loads(path.read_bytes())
    if not payload.get("quarterlyEarnings"):
        raise ValueError("Alpha Vantage returned no earnings data (unsupported symbol, rate limit, or key).")


def fetch_alpha(client: PublicDownloads, symbols: list[str]) -> tuple[pl.DataFrame, dict]:
    key = os.getenv("ALPHAVANTAGE_API_KEY")
    frames = []
    for symbol in symbols if key else ["IBM"]:
        payload = json.loads(client.fetch(
            "https://www.alphavantage.co/query",
            params={"function": "EARNINGS", "symbol": symbol, "apikey": key or "demo"},
            validate=_validate_alpha_payload,
        ).read_bytes())
        rows = payload.get("quarterlyEarnings", [])
        if rows:
            frame = pl.DataFrame(rows).select(
                pl.lit(symbol).alias("symbol"),
                pl.col("fiscalDateEnding").str.to_date(strict=False).alias("period_end"),
                pl.col("reportedDate").str.to_date(strict=False).alias("reported_date"),
                pl.col("reportedEPS").cast(pl.Float64, strict=False).alias("reported_eps"),
                pl.col("estimatedEPS").cast(pl.Float64, strict=False).alias("estimated_eps"),
                pl.col("surprise").cast(pl.Float64, strict=False).alias("surprise"),
                pl.col("reportTime").alias("report_time"),
            )
            frames.append(frame)
    if not frames:
        raise ValueError("Alpha Vantage returned no quarterly earnings records.")
    df = pl.concat(frames)
    valid = df.filter(pl.col("reported_date") >= pl.col("period_end"))
    return valid, {
        "demo_only": not bool(key), "quarantined_rows": df.height - valid.height,
        "missing_consensus": valid["estimated_eps"].null_count(),
        "unknown_report_time": valid.filter(
            ~pl.col("report_time").is_in(["post-market", "pre-market"]).fill_null(False)
        ).height,
        "surprise_mismatches": valid.filter(
            (pl.col("reported_eps") - pl.col("estimated_eps") - pl.col("surprise")).abs() > 0.011
        ).height,
    }


def fetch_cboe(client: PublicDownloads) -> tuple[pl.DataFrame, dict]:
    frames = []
    for name in ("VIX", "VIX3M", "VIX9D", "VVIX"):
        path = client.fetch(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv")
        df = pl.read_csv(path, null_values=[".", ""])
        value_column = "CLOSE" if "CLOSE" in df.columns else name
        frames.append(df.select(
            pl.lit(name).alias("series"),
            pl.col("DATE").str.to_date("%m/%d/%Y").alias("observation_date"),
            pl.col(value_column).cast(pl.Float64).alias("value"),
        ))
    df = pl.concat(frames)
    if df.filter(~pl.col("value").is_finite() | (pl.col("value") <= 0) | pl.col("value").is_null()).height:
        raise ValueError("Cboe file contains missing or invalid volatility closes.")
    coverage = df.group_by("series").agg(
        pl.len().alias("rows"),
        pl.col("observation_date").min().alias("start"),
        pl.col("observation_date").max().alias("end"),
    ).sort("series").to_dicts()
    return df, {"series": coverage}


def fetch_ofr(client: PublicDownloads) -> tuple[pl.DataFrame, dict]:
    payload = json.loads(client.fetch(
        "https://www.financialresearch.gov/financial-stress-index/data/fsi.json"
    ).read_bytes())
    rows = [
        (series, datetime.fromtimestamp(epoch / 1000, UTC).date(), value)
        for series in ("OFRFSI", "Credit", "Funding", "Volatility")
        for epoch, value in payload[series]["data"]
        if value is not None and math.isfinite(value)
    ]
    return pl.DataFrame(rows, schema={
        "series": pl.String, "observation_date": pl.Date, "value": pl.Float64,
    }, orient="row").with_columns(
        pl.lit(None, dtype=pl.Date).alias("available_date"),
        pl.lit(False).alias("vintage_verified"),
    ), {"revision_policy": "latest vintage", "publication_lag_business_days": 2}


def fetch_finra(client: PublicDownloads, today: date) -> tuple[pl.DataFrame, dict]:
    schedule = html.fromstring(client.fetch(
        "https://www.finra.org/filing-reporting/regulatory-filing-systems/short-interest"
    ).read_bytes())
    published = {}
    for table in schedule.xpath("//table"):
        headings = table.xpath('preceding::*[self::h2 or self::h3][1]/text()')
        if not headings or "Short Interest Reporting Dates" not in headings[0]:
            continue
        year = int(headings[0].strip().split()[0])
        for row in table.xpath(".//tr"):
            values = [x.text_content().strip() for x in row.xpath("./td/strong")]
            if len(values) != 3:
                continue
            settled = datetime.strptime(f"{year} {values[0]}", "%Y %B %d").date()
            release = datetime.strptime(f"{year} {values[2]}", "%Y %B %d").date()
            if release < settled:
                release = release.replace(year=year + 1)
            if release <= today:
                published[settled] = release

    # Probe prior dates too, but do not guess missing publication dates.
    candidates = set(sorted(published)[-6:])
    cursor = today
    for _ in range(3):
        prior_month_end = cursor.replace(day=1) - timedelta(days=1)
        for day in (prior_month_end.replace(day=15), prior_month_end):
            if day.weekday() >= 5:
                day -= timedelta(days=day.weekday() - 4)
            candidates.add(day)
        cursor = prior_month_end
    outputs = []
    missing = []
    for settled in sorted(candidates):
        try:
            path = client.fetch(
                f"https://cdn.finra.org/equity/otcmarket/biweekly/shrt{settled:%Y%m%d}.csv", cache_days=7
            )
        except ValueError as exc:
            missing.append(str(exc))
            continue
        df = pl.read_csv(path, separator="|", infer_schema=False).select(
            pl.col("symbolCode").str.strip_chars().str.to_uppercase().str.replace_all(r"\.", "-").alias("symbol"),
            "marketClassCode",
            pl.col("issuerServicesGroupExchangeCode").alias("exchange_code"),
            pl.col("settlementDate").str.to_date("%Y-%m-%d", strict=False).alias("settlement_date"),
            pl.lit(published.get(settled), dtype=pl.Date).alias("publication_date"),
            pl.col("currentShortPositionQuantity").cast(pl.Int64, strict=False).alias("short_shares"),
            pl.col("previousShortPositionQuantity").cast(pl.Int64, strict=False).alias("previous_short_shares"),
            pl.col("daysToCoverQuantity").cast(pl.Float64, strict=False).alias("days_to_cover"),
            pl.col("revisionFlag").alias("revision_flag"),
        )
        outputs.append(df.filter(
            (pl.col("settlement_date") == settled) & (pl.col("short_shares") >= 0) & pl.col("symbol").is_not_null()
        ))
    if not outputs:
        raise ValueError("FINRA files unavailable. " + " | ".join(missing))
    df = pl.concat(outputs)
    usable = df.filter(pl.col("publication_date").is_not_null() & pl.col("revision_flag").is_null())
    return usable, {
        "file_failures": missing, "downloaded_settlement_dates": df["settlement_date"].n_unique(),
        "input_rows": df.height,
        "rows_without_verified_publication_date": df["publication_date"].null_count(),
        "quarantined_rows": df.height - usable.height,
        "revision_flag_values": df.group_by("revision_flag").len().to_dicts(),
    }


def fetch_eia(client: PublicDownloads) -> tuple[pl.DataFrame, dict]:
    root = html.fromstring(client.fetch(
        "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=WCESTUS1&f=W"
    ).read_bytes())
    rows = []
    for row in root.xpath('//tr[td[contains(@class,"B6")]]'):
        first, *cells = [cell.text_content().strip() for cell in row.xpath("./td")]
        year = first[:4]
        for day, val in zip(cells[::2], cells[1::2], strict=True):
            if not day or not val:
                continue
            period = datetime.strptime(f"{year}/{day}", "%Y/%m/%d").date()
            rows.append((period, int(val.replace(",", ""))))
    df = pl.DataFrame(rows, schema={"observation_date": pl.Date, "thousand_barrels": pl.Int64}, orient="row")
    if df.filter(pl.col("thousand_barrels") <= 0).height:
        raise ValueError("EIA returned non-positive crude stocks.")
    return df.with_columns(
        pl.lit(None, dtype=pl.Date).alias("available_date"),
        pl.lit(False).alias("vintage_verified"),
    ), {"revision_policy": "latest vintage", "release_timestamps_verified": False}


def fetch_french(client: PublicDownloads) -> tuple[pl.DataFrame, dict]:
    url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
    with ZipFile(client.fetch(url)) as archive:
        lines = archive.read(archive.namelist()[0]).decode("latin1").splitlines()
    frame = pl.read_csv(BytesIO("\n".join(line for line in lines if line[:8].isdigit()).encode()),
                        has_header=False, new_columns=["date", "market_excess", "size", "value", "rf"])
    daily = frame.with_columns(
        pl.col("date").cast(pl.String).str.to_date("%Y%m%d").alias("date"),
        pl.exclude("date").cast(pl.String).str.strip_chars().cast(pl.Float64) / 100.0,
    )
    value_columns = ["market_excess", "size", "value", "rf"]
    if daily.filter(pl.any_horizontal(pl.col(value_columns).abs() >= 0.99)).height:
        raise ValueError("French daily file contains a missing-value sentinel or invalid factor return.")
    return daily, {"units": "decimal daily returns", "usage": "retrospective attribution"}


def fetch_tsmc(client: PublicDownloads) -> tuple[pl.DataFrame, dict]:
    host = "https://pr.tsmc.com"
    archive_url = f"{host}/english/news-archives"
    page_url = archive_url
    releases = {}
    rejected = []
    for _ in range(6):
        try:
            root = html.fromstring(client.fetch(page_url).read_bytes())
        except ValueError as exc:
            rejected.append(str(exc))
            break
        releases.update({
            anchor.get("href"): (
                anchor.xpath(".//time/text()")[0].strip(),
                anchor.xpath(".//h2")[0].text_content().strip(),
            )
            for anchor in root.xpath('//a[.//h2[contains(.,"Revenue Report")] and .//time]')
        })
        next_pages = root.xpath('//a[@rel="next"]/@href')
        if not next_pages:
            break
        page_url = urljoin(archive_url, next_pages[0])
    # These official archive samples verify depth independently of the paginated listing.
    releases.update({
        "/english/news/2293": ("2001/01/09", "December 2000"),
        "/english/news/3329": ("2026/08/10", "July 2026"),
    })
    rows = []
    for href, (released, title) in releases.items():
        try:
            doc = html.fromstring(client.fetch(f"{host}{href}", cache_days=3650).read_bytes())
        except ValueError as exc:
            rejected.append(str(exc))
            continue
        month = re.search(r"([A-Za-z]+) (20\d{2})", title)
        paragraphs = " ".join(" ".join(p.text_content().split()) for p in doc.xpath("//p"))
        amount = re.search(r"NT\$\s*([\d,.]+)\s*(billion|million)", paragraphs, re.I)
        dates = {node.text_content().strip() for node in doc.xpath("//time")}
        if not month or not amount or released not in dates:
            rejected.append(f"Unverified report fields or release date: {href}")
            continue
        value = float(amount[1].replace(",", "")) / (1000 if amount[2].lower() == "million" else 1)
        rows.append((
            datetime.strptime(month[0], "%B %Y").date(),
            datetime.strptime(released, "%Y/%m/%d").date(),
            value, f"{host}{href}",
        ))
    df = pl.DataFrame(rows, schema={
        "period_month": pl.Date, "available_date": pl.Date, "revenue_ntd_billion": pl.Float64, "url": pl.String,
    }, orient="row")
    return df.filter(
        (pl.col("period_month") < pl.col("available_date")) & (pl.col("revenue_ntd_billion") > 0)
    ), {"unparsed_releases": rejected, "usage": "archive sample; use release date, not period"}


def fetch_sec_issuers(client: PublicDownloads, today: date) -> tuple[pl.DataFrame, dict]:
    """Obtain a current official issuer map for corroborating former-member listings still traded."""
    url = "https://www.sec.gov/files/company_tickers_exchange.json"
    payload = json.loads(client.fetch(url).read_bytes())
    rows = pl.DataFrame(payload["data"], schema=payload["fields"], orient="row")
    frame = rows.filter(pl.col("exchange").is_in(["NYSE", "Nasdaq", "NYSE American", "Cboe", "IEX"])).select(
        pl.col("ticker").str.to_uppercase().str.replace_all(r"\.", "-").alias("symbol"),
        pl.col("cik").cast(pl.String).str.pad_start(10, "0").alias("issuer_cik"),
        "exchange",
        pl.lit(today).alias("snapshot_date"),
    ).unique()
    conflicts = frame.group_by("symbol").len().filter(pl.col("len") > 1)
    return frame.join(conflicts.select("symbol"), on="symbol", how="anti"), {
        "ambiguous_symbols_excluded": conflicts.height,
        "usage": "current official listing cross-check; historical event evidence also required",
    }


def require_no_key_loss(frame: pl.DataFrame, target: Path, key: list[str]) -> None:
    if target.exists():
        removed = pl.scan_parquet(target).select(key).join(
            frame.lazy().select(key), on=key, how="anti",
        ).select(pl.len()).collect().item()
        if removed:
            raise ValueError(
                f"Refresh would discard {removed:,} existing keys. Existing table preserved; "
                "use --replace to explicitly replace the selected table."
            )


# Published research tables are not production model inputs.
RESEARCH_USE = {
    "form4": "event study", "earnings": "event timing only", "alpha": "sample; estimate vintages unverified",
    "cboe": "regime study", "ofr": "research only; revised history", "finra": "dated, unrevised snapshot sample",
    "eia": "research only; release vintages unverified", "french": "retrospective attribution",
    "tsmc": "research sample; sparse releases",
    "sec_issuers": "current official listing identity cross-check",
}
KEYS = {
    "form4": ["accession", "transaction_id"], "earnings": ["accession"],
    "alpha": ["symbol", "period_end"], "cboe": ["series", "observation_date"],
    "ofr": ["series", "observation_date"], "finra": ["symbol", "marketClassCode", "exchange_code", "settlement_date"],
    "eia": ["observation_date"], "french": ["date"], "tsmc": ["period_month"], "sec_issuers": ["symbol"],
}
DATE_COLUMNS = {
    "form4": "available_date", "earnings": "available_date", "alpha": "reported_date",
    "cboe": "observation_date", "ofr": "observation_date", "finra": "settlement_date",
    "eia": "observation_date", "french": "date", "tsmc": "available_date", "sec_issuers": "snapshot_date",
}


def ingest_signal_sources(
    store: LakehouseStore,
    sources: tuple[str, ...],
    user_agent: str,
    start_year: int,
    alpha_symbols: list[str],
    refresh: bool = False,
    replace: bool = False,
    progress: Callable[[str], None] = print,
) -> Path:
    today = datetime.now(UTC).date()
    report = store.create_run_dir("signal_data_dq")
    client = PublicDownloads(store.paths.raw_dir, user_agent, refresh)
    loaders = {
        "form4": lambda: fetch_form4(client, start_year, today),
        "alpha": lambda: fetch_alpha(client, alpha_symbols),
        "finra": lambda: fetch_finra(client, today),
        "earnings": lambda: fetch_earnings(client),
        "cboe": lambda: fetch_cboe(client), "ofr": lambda: fetch_ofr(client),
        "eia": lambda: fetch_eia(client), "french": lambda: fetch_french(client),
        "tsmc": lambda: fetch_tsmc(client), "sec_issuers": lambda: fetch_sec_issuers(client, today),
    }
    results = {}
    for source in sources:
        client.sources.clear()
        progress(f"Downloading and auditing {source}...")
        outcome: dict = {"usage": RESEARCH_USE[source]}
        try:
            frame, checks = loaders[source]()
            day = DATE_COLUMNS[source]
            key = KEYS[source]
            invalid_dates = frame.filter(pl.col(day).is_null() | (pl.col(day) > today)).height
            duplicates = frame.height - frame.select(key).n_unique()
            null_keys = frame.filter(pl.any_horizontal(pl.col(key).is_null())).height
            outcome.update(
                rows=frame.height, first=frame[day].min(), last=frame[day].max(),
                duplicate_keys=duplicates, null_keys=null_keys, invalid_dates=invalid_dates, checks=checks,
            )
            if frame.is_empty() or invalid_dates or duplicates or null_keys or checks.get("archive_gaps"):
                raise ValueError("DQ gate failed. Previously published table preserved.")
            path = store.paths.curated_dir / f"{TABLES[source]}.parquet"
            if not replace and source != "sec_issuers":
                require_no_key_loss(frame, path, key)
            store.write_parquet_atomic(frame.sort([day, *[k for k in key if k != day]]), path)
            outcome.update(status="published", table=TABLES[source], sha256=file_sha256(path))
            progress(f"  {frame.height:,} validated rows")
        except (ValueError, KeyError, OSError, BadZipFile, LxmlError, pl.exceptions.PolarsError) as exc:
            outcome.update(status="quarantined", error=str(exc))
            progress(f"  {exc}")
        outcome["provenance"] = list(client.sources)
        results[source] = outcome

    store.write_json(results, report / "metrics.json")
    lines = [
        "# Public signal datasets and quality checks", "",
        "| Source | Status | Rows | Coverage | Usage |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for source, result in results.items():
        lines.append(
            f"| {source} | {result['status']} | {result.get('rows', 0):,} | "
            f"{result.get('first', '')} to {result.get('last', '')} | {result['usage']} |"
        )
    for source, result in results.items():
        lines.extend(["", f"## {source}", ""])
        if result.get("error"):
            lines.append(result["error"])
        for key, value in result.get("checks", {}).items():
            lines.append(f"- **{key.replace('_', ' ')}** — {value}")
    (report / "report.md").write_text("\n".join(lines) + "\n")
    return report
