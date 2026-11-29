"""
PBI-17 - Retrieve the incoming customer / order / label CSV files from supplied URLs.

    from src.etl.fetch import fetch_batch
    batch = fetch_batch(customers_url, orders_url, labels_url)        # tag derived from the URLs
    batch.customers, batch.orders, batch.labels                       # raw DataFrames -> transform_batch(...)
    batch.batch_tag                                                   # e.g. "etl_02"

What it does
  * downloads the three files in parallel (retry + backoff on connection errors, timeouts, 429 and 5xx;
    no retry on 404 / 401 / 403, where retrying cannot help)
  * saves each file as data/raw/<table>_<batch_tag>.csv, so a failed run can be replayed without downloading
    again:   python -m src.etl.etl_pipeline --suffix <batch_tag>
  * reads each file with the team's reader (src.cleaning.read_csv: IDs stay text) and checks that it is a
    CSV, not empty, and has the columns the cleaning step needs
  * reports EVERY problem at once (which file, which URL, what to do), not just the first
  * works on its own, with no Prefect server and no database

Batch tag (hands-off: nobody types it)
  1. an explicit tag passed in by the caller wins (manual runs);
  2. else, if all three file names share a suffix - customers_etl_02.csv, orders_etl_02.csv,
     labels_etl_02.csv -> "etl_02";
  3. else "url_" + 8 hex characters of a hash of the three URLs. The same URLs always give the same tag, so a
     batch that is sent twice is recognised as already loaded. "base" is reserved for the historical data.
  Tags are limited to letters, digits, "_" and "-", max 32 characters (the RDS column is VARCHAR(32)).

Configuration (optional environment variables)
    ETL_MAX_MB          refuse a file bigger than this (default 500)
    ETL_ALLOWED_HOSTS   comma-separated host names; if set, only these hosts are fetched

Try it on its own:
    python -m src.etl.fetch <customers_url> <orders_url> <labels_url> [--batch-tag etl_02]
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit, urlunsplit

import pandas as pd
import requests

from src.cleaning import CUSTOMER_COLS, LABEL_COLS, ORDER_COLS, read_csv

log = logging.getLogger(__name__)

TABLES = ("customers", "orders", "labels")
EXPECTED_COLUMNS = {"customers": CUSTOMER_COLS, "orders": ORDER_COLS, "labels": LABEL_COLS}
RESERVED_TAGS = {"base"}
MAX_TAG_LEN = 32
DEFAULT_DEST = "data/raw"
CONNECT_TIMEOUT, READ_TIMEOUT = 10, 120
_HTML_START = (b"<!doctype html", b"<html", b"<head", b"<?xml")


class FetchError(RuntimeError):
    """One or more files could not be retrieved or read. .problems lists each one."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(f"{len(problems)} problem(s) retrieving the batch:\n  - " + "\n  - ".join(problems))


class _Problem(Exception):
    """Internal: a clear one-line message about one file."""


@dataclass
class FetchResult:
    batch_tag: str
    customers: pd.DataFrame
    orders: pd.DataFrame
    labels: pd.DataFrame
    files: dict[str, Path] = field(default_factory=dict)
    urls: dict[str, str] = field(default_factory=dict)
    megabytes: float = 0.0
    seconds: float = 0.0


# ---------------------------------------------------------------------------
# Batch tag
# ---------------------------------------------------------------------------
def sanitize_tag(text: str) -> str:
    """Letters, digits, '_' and '-' only; at most MAX_TAG_LEN characters."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(text)).strip("_-")[:MAX_TAG_LEN]


def _file_stem(url: str) -> str:
    name = unquote(Path(urlsplit(url).path).name)
    return re.sub(r"\.(csv|txt)(\.gz|\.zip|\.bz2)?$", "", name, flags=re.IGNORECASE)


def derive_batch_tag(customers_url: str, orders_url: str, labels_url: str) -> str:
    """Tag for a batch identified only by its URLs (see the module docstring for the rules)."""
    suffixes = []
    for table, url in zip(TABLES, (customers_url, orders_url, labels_url)):
        m = re.fullmatch(rf"{table}[_-](.+)", _file_stem(url), flags=re.IGNORECASE)
        suffixes.append(sanitize_tag(m.group(1)) if m else "")
    if suffixes[0] and len(set(suffixes)) == 1 and suffixes[0].lower() not in RESERVED_TAGS:
        return suffixes[0]
    digest = hashlib.sha1("\n".join((customers_url, orders_url, labels_url)).encode("utf-8")).hexdigest()[:8]
    return f"url_{digest}"


def validate_tag(tag: str) -> str:
    """Return a clean tag, or raise ValueError saying what is wrong (used for tags typed by a person)."""
    clean = sanitize_tag(tag)
    if not clean:
        raise ValueError(f"batch tag {tag!r} has no usable characters (use letters, digits, '_' or '-')")
    if clean != tag:
        log.warning("batch tag %r cleaned to %r (letters, digits, '_' and '-' only, max %d characters)", tag, clean, MAX_TAG_LEN)
    return clean


# ---------------------------------------------------------------------------
# One file
# ---------------------------------------------------------------------------
def normalise_url(url: str) -> str:
    """Check the scheme and turn common 'share page' links into direct-download links."""
    url = (url or "").strip()
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise _Problem(f"'{url}' is not a valid http(s) URL")
    allowed = [h.strip().lower() for h in os.getenv("ETL_ALLOWED_HOSTS", "").split(",") if h.strip()]
    if allowed and parts.hostname.lower() not in allowed:
        raise _Problem(f"host '{parts.hostname}' is not in ETL_ALLOWED_HOSTS ({', '.join(allowed)})")
    host = parts.hostname.lower()
    if host == "drive.google.com":                      # .../file/d/<id>/view  ->  uc?export=download&id=<id>
        m = re.search(r"/file/d/([^/]+)", parts.path)
        file_id = m.group(1) if m else parse_qs(parts.query).get("id", [None])[0]
        if file_id:
            return f"https://drive.google.com/uc?export=download&id={file_id}"
    if host.endswith("dropbox.com"):                    # ?dl=0 -> ?dl=1
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "dl=1", ""))
    if host == "github.com" and "/blob/" in parts.path:  # .../blob/... -> raw.githubusercontent.com/...
        return "https://raw.githubusercontent.com" + parts.path.replace("/blob/", "/", 1)
    return url


def _download(table: str, url: str, dest: Path, timeout: tuple[float, float], retries: int, backoff: float) -> int:
    """Stream one URL to `dest`. Returns bytes written. Raises _Problem with a clear message."""
    direct = normalise_url(url)
    max_bytes = int(float(os.getenv("ETL_MAX_MB", "500")) * 1024 * 1024)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = ""
    for attempt in range(retries + 1):
        if attempt:
            wait = backoff * (2 ** (attempt - 1))
            log.warning("%s: retry %d/%d in %.0fs (%s)", table, attempt, retries, wait, last)
            time.sleep(wait)
        try:
            with requests.get(direct, stream=True, timeout=timeout, allow_redirects=True) as resp:
                code = resp.status_code
                if code in (401, 403):
                    raise _Problem(f"{table}: access denied (HTTP {code}) for {url} - is the link public / still valid?")
                if code == 404:
                    raise _Problem(f"{table}: file not found (HTTP 404) at {url}")
                if code == 429 or code >= 500:
                    last = f"HTTP {code}"
                    continue
                if code >= 400:
                    raise _Problem(f"{table}: server refused the request (HTTP {code}) for {url}")
                if "text/html" in resp.headers.get("Content-Type", "").lower():
                    raise _Problem(f"{table}: {url} returned a web page, not a CSV - use a direct download link")
                size = 0
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        if size == 0 and chunk.lstrip()[:15].lower().startswith(_HTML_START):
                            raise _Problem(f"{table}: {url} returned a web page, not a CSV - use a direct download link")
                        size += len(chunk)
                        if size > max_bytes:
                            raise _Problem(f"{table}: file is larger than ETL_MAX_MB ({max_bytes // 1024 // 1024} MB)")
                        fh.write(chunk)
            if size == 0:
                raise _Problem(f"{table}: downloaded file is empty ({url})")
            tmp.replace(dest)
            return size
        except (requests.ConnectionError, requests.Timeout) as exc:
            last = f"{type(exc).__name__}"
        except requests.RequestException as exc:
            raise _Problem(f"{table}: download failed ({type(exc).__name__}: {exc}) for {url}") from exc
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    raise _Problem(f"{table}: could not download {url} after {retries + 1} attempts ({last}) - "
                   "check the link, the network, and that the server is up")


def _read(table: str, path: Path, url: str) -> pd.DataFrame:
    """Parse a downloaded CSV and check it looks like the right table."""
    try:
        df = read_csv(path)
    except pd.errors.EmptyDataError:
        raise _Problem(f"{table}: file from {url} is empty or has no header row") from None
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise _Problem(f"{table}: file from {url} is not a readable CSV ({type(exc).__name__}: {exc})") from None
    missing = [c for c in EXPECTED_COLUMNS[table] if c not in df.columns]
    if missing:
        raise _Problem(f"{table}: file from {url} is missing required column(s) {missing} "
                       f"(is this the {table} file? columns found: {list(df.columns)[:8]})")
    if df.empty:
        raise _Problem(f"{table}: file from {url} has a header but no rows")
    return df


def _fetch_one(table, url, dest, timeout, retries, backoff):
    t0 = time.time()
    try:
        size = _download(table, url, dest, timeout, retries, backoff)
        df = _read(table, dest, url)
    except _Problem as exc:
        return table, None, 0, str(exc)
    log.info("%s: %s rows, %.1f MB in %.1fs <- %s", table, f"{len(df):,}", size / 1e6, time.time() - t0, url)
    return table, df, size, None


# ---------------------------------------------------------------------------
# Whole batch
# ---------------------------------------------------------------------------
def fetch_batch(customers_url: str, orders_url: str, labels_url: str, batch_tag: str | None = None,
                dest_dir: str | Path = DEFAULT_DEST, timeout: tuple[float, float] = (CONNECT_TIMEOUT, READ_TIMEOUT),
                retries: int = 2, backoff: float = 2.0) -> FetchResult:
    """Download + read the three CSVs of one batch. Raises FetchError listing every problem found."""
    t0 = time.time()
    urls = {"customers": customers_url, "orders": orders_url, "labels": labels_url}
    problems = [f"{t}: no URL supplied" for t, u in urls.items() if not (u or "").strip()]
    if problems:
        raise FetchError(problems)
    tag = validate_tag(batch_tag) if batch_tag else derive_batch_tag(customers_url, orders_url, labels_url)
    dest = Path(dest_dir)
    log.info("Fetching batch '%s' (3 files in parallel)", tag)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(_fetch_one, t, urls[t], dest / f"{t}_{tag}.csv", timeout, retries, backoff) for t in TABLES]
        results = [f.result() for f in futures]

    problems = [msg for _, _, _, msg in results if msg]
    if problems:
        raise FetchError(problems)
    frames = {t: df for t, df, _, _ in results}
    size = sum(s for _, _, s, _ in results)
    out = FetchResult(tag, frames["customers"], frames["orders"], frames["labels"],
                      files={t: dest / f"{t}_{tag}.csv" for t in TABLES}, urls=urls,
                      megabytes=round(size / 1e6, 1), seconds=round(time.time() - t0, 1))
    log.info("Batch '%s' retrieved: %.1f MB in %.1fs, saved to %s", tag, out.megabytes, out.seconds, dest)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="PBI-17: download one batch (customers / orders / labels CSV URLs).")
    p.add_argument("customers_url")
    p.add_argument("orders_url")
    p.add_argument("labels_url")
    p.add_argument("--batch-tag", default=None, help="default: derived from the URLs")
    p.add_argument("--dest-dir", default=DEFAULT_DEST)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        r = fetch_batch(a.customers_url, a.orders_url, a.labels_url, a.batch_tag, a.dest_dir)
    except FetchError as exc:
        log.error("%s", exc)
        raise SystemExit(1) from exc
    print(f"batch_tag={r.batch_tag}  customers={len(r.customers):,}  orders={len(r.orders):,}  labels={len(r.labels):,}")


if __name__ == "__main__":
    main()
