from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

import polars as pl

from quant_platform.event_study import insider_clusters, match_issuer_events, session_outcomes
from quant_platform.ingest.signal_sources import load_form4_archive


def test_form4_uses_filing_date_and_quarantines_bad_transactions(tmp_path: Path) -> None:
    archive = tmp_path / "form4.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(
            "SUBMISSION.tsv",
            "ACCESSION_NUMBER\tISSUERCIK\tISSUERTRADINGSYMBOL\tFILING_DATE\tDOCUMENT_TYPE\tAFF10B5ONE\n"
            "original\t123\tAAA\t06-Jan-2026\t4\tN\n"
            "amendment\t123\tAAA\t07-Jan-2026\t4/A\tN\n",
        )
        z.writestr(
            "REPORTINGOWNER.tsv",
            "ACCESSION_NUMBER\tRPTOWNERCIK\tRPTOWNER_RELATIONSHIP\n"
            "original\t10\tOfficer\n",
        )
        z.writestr(
            "NONDERIV_TRANS.tsv",
            "ACCESSION_NUMBER\tNONDERIV_TRANS_SK\tSECURITY_TITLE\tTRANS_DATE\tTRANS_CODE\t"
            "TRANS_SHARES\tTRANS_PRICEPERSHARE\tSHRS_OWND_FOLWNG_TRANS\tEQUITY_SWAP_INVOLVED\n"
            "original\t1\tCommon Stock\t05-Jan-2026\tP\t2000\t50\t3000\tN\n"
            "original\t2\tCommon Stock\t07-Jan-2026\tP\t2000\t50\t3000\tN\n"
            "amendment\t3\tCommon Stock\t05-Jan-2026\tP\t2000\t55\t3000\tN\n",
        )
    trades, checks = load_form4_archive(archive)
    assert trades["available_date"].to_list() == [date(2026, 1, 6)]
    assert trades["notional"].to_list() == [100_000]
    assert trades["planned_10b5_1"].to_list() == [False]
    assert checks["source_amendments"] == checks["quarantined_rows"] == 1


def test_dated_identity_match_and_weekend_cluster_entry() -> None:
    old = date(2022, 6, 7)
    late = date(2022, 6, 11)
    events = pl.DataFrame({
        "symbol": ["FB", "META", "META", "FB"],
        "issuer_cik": ["same", "same", "reused", "same"],
        "available_date": [old, late, late, late],
        "owner_cik": ["1", "2", "3", "4"],
        "notional": [55_000.0] * 4,
    })
    issuers = pl.DataFrame({"symbol": ["META"], "issuer_cik": ["same"]})
    matched = match_issuer_events(events, issuers)
    assert set(matched["owner_cik"]) == {"1", "2"}
    sessions = [date(2022, 6, day) for day in (7, 8, 9, 10, 13, 14)]
    cluster = insider_clusters(matched, sessions)
    assert cluster["available_date"].to_list() == [late]
    assert cluster["signal_date"].to_list() == [date(2022, 6, 10)]


def test_event_outcomes_do_not_skip_a_missing_or_zero_volume_fill() -> None:
    dates = [date(2026, 1, 1) + timedelta(days=i) for i in range(23)]
    candidates = pl.DataFrame({"symbol": ["AAA", "BBB"], "signal_date": [dates[0], dates[0]]})
    rows = [(d, s, 100.0, 0 if s == "AAA" and d == dates[1] else 10_000)
            for d in dates for s in ("AAA", "BBB", "SPY")]
    prices = pl.DataFrame(rows, schema=["date", "symbol", "adj_close", "volume"], orient="row")
    results = session_outcomes(candidates, prices, dates, 10)
    assert set(results["entry_date"]) == {dates[1]}
    assert results.filter(pl.col("symbol") == "AAA")["net_excess_vs_spy"].null_count() == 3
    values = results.filter(pl.col("symbol") == "BBB")["net_excess_vs_spy"]
    assert len(values) == 3 and (values < 0).all()


def test_signal_refresh_rejects_lost_keys(tmp_path: Path) -> None:
    import pytest

    from quant_platform.ingest.signal_sources import require_no_key_loss

    target = tmp_path / "signals.parquet"
    existing = pl.DataFrame({"symbol": ["AAA", "BBB"], "value": [1, 2]})
    existing.write_parquet(target)
    with pytest.raises(ValueError, match="discard 1 existing keys"):
        require_no_key_loss(existing.head(1), target, ["symbol"])
    require_no_key_loss(existing.reverse(), target, ["symbol"])
    assert pl.read_parquet(target).equals(existing)
