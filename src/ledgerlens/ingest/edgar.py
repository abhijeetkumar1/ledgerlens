"""SEC EDGAR: ticker -> CIK -> the latest 10-K filings -> the primary 10-K document (no exhibits).

Downloads are cached by accession number under data/raw/: an accession is immutable, so the bytes never change.
SEC asks for a descriptive User-Agent ("Name email") and at most 10 requests/s.
"""
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from ledgerlens import config

DELAY_S = 0.2  # stay well under SEC's 10 req/s fair-access limit


@dataclass(frozen=True)
class Filing:
    ticker: str
    cik: int
    company: str        # EDGAR's filer name, e.g. "MICROSOFT CORP"
    accession: str
    filing_date: str
    period_end: str
    primary_doc: str

    @property
    def fiscal_year(self) -> int:
        # fiscal year = the year the period ends (AAPL: Sep, MSFT: Jun, NVDA: late Jan -> matches their FY naming)
        return int(self.period_end[:4])

    @property
    def url(self) -> str:
        return f"https://www.sec.gov/Archives/edgar/data/{self.cik}/{self.accession.replace('-', '')}/{self.primary_doc}"

    def to_dict(self) -> dict:
        return {**asdict(self), "fiscal_year": self.fiscal_year, "url": self.url}


class Edgar:
    def __init__(self, user_agent: str = config.SEC_USER_AGENT, raw_dir: Path | None = None):
        # checked on the first request, not here: reading already-downloaded filings (data/raw) needs no network
        self.user_agent = user_agent
        self.http = httpx.Client(headers={"User-Agent": user_agent or "-"}, timeout=60, follow_redirects=True)
        self.raw_dir = raw_dir or config.DATA_DIR / "raw"
        self._tickers: dict[str, int] | None = None
        self._submissions: dict[int, dict] = {}

    def _get(self, url: str) -> httpx.Response:
        if not self.user_agent or "@" not in self.user_agent:
            raise SystemExit("Set SEC_USER_AGENT='Your Name you@example.com' in .env (SEC requires it)")
        time.sleep(DELAY_S)
        resp = self.http.get(url)
        resp.raise_for_status()
        return resp

    def cik(self, ticker: str) -> int:
        if self._tickers is None:
            rows = self._get("https://www.sec.gov/files/company_tickers.json").json().values()
            self._tickers = {r["ticker"].upper(): r["cik_str"] for r in rows}
        try:
            return self._tickers[ticker.upper()]
        except KeyError:
            raise ValueError(f"unknown ticker {ticker!r} (not in SEC's company_tickers.json)") from None

    def _subs(self, cik: int) -> dict:
        if cik not in self._submissions:
            self._submissions[cik] = self._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
        return self._submissions[cik]

    def _filings(self, ticker: str) -> list[Filing]:
        cik = self.cik(ticker)
        subs = self._subs(cik)
        recent = subs["filings"]["recent"]
        return [Filing(ticker.upper(), cik, subs.get("name", ""), recent["accessionNumber"][i], recent["filingDate"][i],
                       recent["reportDate"][i], recent["primaryDocument"][i])
                for i, form in enumerate(recent["form"]) if form == "10-K"]  # 10-K/A amendments skipped

    def latest_10ks(self, ticker: str, n: int) -> list[Filing]:
        out = self._filings(ticker)[:n]  # EDGAR lists newest first
        if not out:
            raise ValueError(f"{ticker}: no 10-K filings on EDGAR (foreign filers file 20-F/40-F instead)")
        return out

    def by_accession(self, ticker: str, accession: str) -> Filing:
        for f in self._filings(ticker):
            if f.accession == accession:
                return f
        raise ValueError(f"{ticker}: 10-K {accession} not in EDGAR's recent filings")

    def download(self, f: Filing) -> str:
        path = self.raw_dir / f"{f.accession}.html"
        if not path.exists():
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self._get(f.url).content)
        return path.read_text(encoding="utf-8", errors="ignore")
