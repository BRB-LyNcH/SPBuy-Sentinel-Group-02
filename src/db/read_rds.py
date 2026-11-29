"""
Read the three RDS tables (ALL batches) into DataFrames, in the way the retrain needs them.

Used by src/retrain_models.py (production) and by the timing script, so what is timed is what runs.

Modes (env RDS_READ_MODE, default "sequential"):
    sequential  one table after another, only the columns the feature code uses
    parallel    the three tables at the same time, one connection each
    stream      one table after another, streamed from the server in chunks (lower memory, may be faster/slower)

Time it on your own machine (needs .env with DB_*):
    python -m src.db.read_rds                       # every mode once, plus the old SELECT * for comparison
    python -m src.db.read_rds --repeat 2 --modes sequential parallel
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import logging
import os
import time

import pandas as pd

from src.cleaning import CUSTOMER_COLS, LABEL_COLS, ORDER_COLS

log = logging.getLogger(__name__)

TABLE_COLUMNS = {"customers": CUSTOMER_COLS, "orders": ORDER_COLS, "labels": LABEL_COLS}
MODES = ("sequential", "parallel", "stream")
CHUNK_ROWS = 200_000


def _sql(table: str, star: bool = False) -> str:
    cols = "*" if star else ", ".join(TABLE_COLUMNS[table])
    return f"SELECT {cols} FROM {table}"


def _timed(fn, *args):
    t = time.time()
    df = fn(*args)
    return df, round(time.time() - t, 1)


def _read_plain(sql: str, engine) -> pd.DataFrame:
    return pd.read_sql(sql, con=engine)


def _read_stream(sql: str, engine) -> pd.DataFrame:
    with engine.connect().execution_options(stream_results=True) as conn:
        return pd.concat(pd.read_sql(sql, conn, chunksize=CHUNK_ROWS), ignore_index=True)


def read_tables(engine, mode: str | None = None, star: bool = False) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    """Return ({table: DataFrame}, {table: seconds}). star=True reproduces the old SELECT * (for timing only)."""
    mode = (mode or os.getenv("RDS_READ_MODE", "sequential")).strip().lower()
    if mode not in MODES:
        raise ValueError(f"RDS_READ_MODE must be one of {MODES}, got '{mode}'")
    reader = _read_stream if mode == "stream" else _read_plain
    tables = ("customers", "orders", "labels")
    frames, secs = {}, {}
    if mode == "parallel":
        with cf.ThreadPoolExecutor(max_workers=3, thread_name_prefix="rds-read") as pool:
            futs = {t: pool.submit(_timed, reader, _sql(t, star), engine) for t in tables}
            for t in tables:
                frames[t], secs[t] = futs[t].result()
    else:
        for t in tables:
            frames[t], secs[t] = _timed(reader, _sql(t, star), engine)
    return frames, secs


def main() -> None:
    p = argparse.ArgumentParser(description="Time reading all of RDS in each mode.")
    p.add_argument("--modes", nargs="+", default=["sequential", "parallel", "stream", "star"],
                   help="any of sequential parallel stream star (star = old SELECT *, sequential)")
    p.add_argument("--repeat", type=int, default=1)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    from src.db.load_rds import get_engine
    engine = get_engine()
    engine.connect().close()                       # pay the connection setup once, outside the timings
    rows = []
    for rep in range(1, a.repeat + 1):
        for m in a.modes:
            t0 = time.time()
            frames, secs = read_tables(engine, "sequential" if m == "star" else m, star=(m == "star"))
            total = round(time.time() - t0, 1)
            n = {t: len(f) for t, f in frames.items()}
            rows.append({"run": rep, "mode": m, "total_s": total, **{f"{t}_s": s for t, s in secs.items()},
                         "rows": f"{n['customers']:,}/{n['orders']:,}/{n['labels']:,}"})
            print(rows[-1], flush=True)
            del frames
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print("\n(per-table seconds are each table's own read time; in parallel mode they overlap, so total < their sum)")


if __name__ == "__main__":
    main()
