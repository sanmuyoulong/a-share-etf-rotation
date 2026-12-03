"""下载同一供应商的后复权 ETF 日线，保留已审计的历史缺档。"""
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from etf_lab import SYMBOLS, read_prices

URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
START, END = "2020-10-01", "2025-12-31"
YEARS = range(2020, 2026)
ROOT = Path(__file__).resolve().parent / "data"


def download_batch(job):
    symbol, year = job
    ticker = ("sz" if symbol.startswith("15") else "sh") + symbol
    cache = ROOT / f"tencent_hfq_{ticker}_{year}.json"
    if cache.exists():
        return symbol, year, json.loads(cache.read_text(encoding="utf-8"))
    start = START if year == 2020 else f"{year}-01-01"
    query = urlencode({"param": f"{ticker},day,{start},{year}-12-31,320,hfq"})
    request = Request(f"{URL}?{query}", headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=15) as response:
                rows = json.load(response)["data"][ticker]["hfqday"]
            if not rows:
                raise ValueError("Empty data")
            break
        except (OSError, ValueError, KeyError) as error:
            if attempt == 2:
                raise RuntimeError(f"{ticker} / {year}: no adjusted history ({error})") from error
            sleep(attempt + 1)
    cache.write_text(json.dumps(rows), encoding="utf-8")
    return symbol, year, rows


def main():
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "history.csv"
    marker = path.with_suffix(".json")
    if path.exists() or marker.exists():
        if path.exists() and marker.exists():
            meta = json.loads(marker.read_text(encoding="utf-8"))
            if meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest():
                read_prices(path)
                print(f"Existing verified snapshot: {path}")
                return
        raise RuntimeError(f"Existing incomplete or modified snapshot in {ROOT}; review it first.")
    days = {symbol: set() for symbol in SYMBOLS}
    raw_rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for symbol, year, rows in pool.map(download_batch, [(s, y) for s in SYMBOLS for y in YEARS]):
            for date, open_, close, *_ in rows:
                if not date.startswith(f"{year}-"):
                    continue
                raw_rows.append((date, symbol, open_, close))
                days[symbol].add(date)
    start = max(min(ds) for ds in days.values())
    end = min(max(ds) for ds in days.values())
    window = {d for d in set.union(*days.values()) if start <= d <= end}
    gaps = {symbol: sorted(window - ds) for symbol, ds in days.items() if window - ds}
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("date", "symbol", "open", "close"))
    writer.writerows(sorted(row for row in raw_rows if start <= row[0] <= end))
    raw = buffer.getvalue().encode("utf-8")
    staging = path.with_suffix(".part")
    staging.write_bytes(raw)
    try:
        opens, _ = read_prices(staging)
    except Exception:
        staging.unlink()
        raise
    details = {"source": "Tencent Finance ETF daily K-line", "endpoint": URL, "adjustment": "hfq",
               "request_from": START, "request_to": END, "symbols": list(SYMBOLS),
               "sessions": len(opens), "rows": len(opens) * len(SYMBOLS) - sum(map(len, gaps.values())),
               "first_date": start, "last_date": end, "verified_gaps": gaps,
               "assembled_utc": datetime.now(timezone.utc).isoformat(),
               "sha256": hashlib.sha256(raw).hexdigest()}
    staging.replace(path)
    marker.write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(f"Saved {details['rows']} rows for {start}–{end}; gaps: {gaps}")


if __name__ == "__main__":
    main()
