"""
Fetch financial filings from SEC EDGAR.

Supports 10-K (annual), 10-Q (quarterly) and 8-K (earnings call) form types.
Downloads full-text submissions and caches them locally as JSON.
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://data.sec.gov"
SUBMISSIONS_URL = f"{BASE_URL}/submissions/CIK{{cik:010d}}.json"
FILING_URL = f"{BASE_URL}/Archives/edgar/data/{{cik}}/{{accession}}/{{filename}}"

# SEC requires a user-agent header identifying the requester
HEADERS = {
    "User-Agent": "FinDocIntel research@findocintel.com",
    "Accept-Encoding": "gzip, deflate",
}

# Respect SEC rate limit: 10 requests/second
REQUEST_DELAY = 0.11


class EDGARFetcher:
    """Fetches and caches SEC EDGAR filings."""

    def __init__(self, raw_dir: Path, form_types: list[str] | None = None):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.form_types = form_types or ["10-K", "10-Q"]
        self.session = requests.Session()
        self.session.headers.update(HEADERS)

    def get_cik(self, ticker: str) -> Optional[int]:
        """Resolve a ticker symbol to a CIK number via SEC company search."""
        url = f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&dateRange=custom&startdt=2020-01-01&forms=10-K"
        # Use the company tickers JSON endpoint for reliability
        tickers_url = "https://www.sec.gov/files/company_tickers.json"
        try:
            resp = self.session.get(tickers_url, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            ticker_upper = ticker.upper()
            for entry in data.values():
                if entry.get("ticker", "").upper() == ticker_upper:
                    return int(entry["cik_str"])
            logger.warning("Ticker %s not found in SEC tickers list.", ticker)
            return None
        except requests.RequestException as e:
            logger.error("Failed to resolve ticker %s: %s", ticker, e)
            return None

    def get_submissions(self, cik: int) -> dict:
        """Fetch the submissions metadata for a given CIK."""
        url = SUBMISSIONS_URL.format(cik=cik)
        cache_path = self.raw_dir / f"submissions_{cik}.json"
        if cache_path.exists():
            return json.loads(cache_path.read_text())
        time.sleep(REQUEST_DELAY)
        resp = self.session.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        cache_path.write_text(json.dumps(data, indent=2))
        return data

    def list_filings(self, cik: int, max_filings: int = 5) -> list[dict]:
        """Return a list of recent filings matching self.form_types."""
        submissions = self.get_submissions(cik)
        recent = submissions.get("filings", {}).get("recent", {})

        forms = recent.get("form", [])
        accessions = recent.get("accessionNumber", [])
        dates = recent.get("filingDate", [])
        primary_docs = recent.get("primaryDocument", [])

        filings = []
        for form, accession, date, doc in zip(forms, accessions, dates, primary_docs):
            if form in self.form_types:
                filings.append({
                    "cik": cik,
                    "form": form,
                    "accession": accession.replace("-", ""),
                    "accession_raw": accession,
                    "date": date,
                    "primary_doc": doc,
                })
            if len(filings) >= max_filings:
                break
        return filings

    def fetch_filing_text(self, filing: dict) -> Optional[str]:
        """Download the primary document for a filing and return its text."""
        cik = filing["cik"]
        accession = filing["accession"]
        filename = filing["primary_doc"]

        cache_path = self.raw_dir / f"{cik}_{accession}_{filename}.txt"
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8", errors="replace")

        url = FILING_URL.format(cik=cik, accession=accession, filename=filename)
        time.sleep(REQUEST_DELAY)
        try:
            resp = self.session.get(url, timeout=30)
            resp.raise_for_status()
            text = resp.text
            cache_path.write_text(text, encoding="utf-8")
            logger.info("Fetched filing: CIK=%s ACC=%s", cik, accession)
            return text
        except requests.RequestException as e:
            logger.error("Failed to fetch filing %s: %s", url, e)
            return None

    def fetch_company(self, ticker: str, max_filings: int = 5) -> list[dict]:
        """
        Full pipeline: ticker → CIK → filings metadata → filing texts.

        Returns a list of dicts with filing metadata + 'text' key.
        """
        cik = self.get_cik(ticker)
        if cik is None:
            raise ValueError(f"Cannot resolve ticker: {ticker}")

        filings = self.list_filings(cik, max_filings=max_filings)
        logger.info("Found %d filings for %s (CIK=%s)", len(filings), ticker, cik)

        results = []
        for filing in filings:
            text = self.fetch_filing_text(filing)
            if text:
                filing["text"] = text
                filing["ticker"] = ticker
                results.append(filing)
        return results


def fetch_benchmark_corpus(
    tickers: list[str],
    raw_dir: Path,
    max_filings_per_ticker: int = 3,
) -> None:
    """Fetch filings for a list of tickers and save metadata index."""
    fetcher = EDGARFetcher(raw_dir=raw_dir)
    index = []
    for ticker in tickers:
        try:
            filings = fetcher.fetch_company(ticker, max_filings=max_filings_per_ticker)
            for f in filings:
                meta = {k: v for k, v in f.items() if k != "text"}
                index.append(meta)
            logger.info("Fetched %d filings for %s", len(filings), ticker)
        except Exception as e:
            logger.error("Error fetching %s: %s", ticker, e)

    index_path = raw_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=2))
    logger.info("Saved filing index to %s", index_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    SP500_SAMPLE = [
        "AAPL", "MSFT", "JPM", "BAC", "GS",
        "WFC", "C", "BLK", "AXP", "V",
    ]
    fetch_benchmark_corpus(
        tickers=SP500_SAMPLE,
        raw_dir=Path("data/raw"),
        max_filings_per_ticker=3,
    )
