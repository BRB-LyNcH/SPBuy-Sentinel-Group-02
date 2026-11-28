"""
PBI-23: Jayden's business analytics for SP-buy Trust & Safety analysts.

Three questions, each answered by a SQL query that runs INSIDE RDS over the ENTIRE dataset
(historical base data + every ETL batch loaded so far - nothing is sampled or filtered), so only small
aggregate tables travel to Python. Pandas / matplotlib / seaborn then turn them into charts and a report.

The three analyses are deliberately different from Zin's (order value & basket size, weekday / monthly
trend / workload per country, customer 50-day activity / cancel / refund counts and watch-list rule) and
Joshua's (payment x collection type, account tenure x mobile verification, linked-account rings and top
customers):

  Q1  Customer spend profile         Does a customer's 50-day SPEND level, and an order that is out of
                                     character for THAT customer's usual order size, signal fraud?
  Q2  Where the money goes           Per country: how much of the money (GMV) is lost to fraud vs paid out
                                     in refunds, and how fraud relates to refunded / never-refunded orders.
  Q3  Same-day order velocity        Does a customer placing several orders on the same day signal fraud,
                                     and where (country) is that signal strongest?

Outputs (default reports/jayden/, file names prefixed jayden_ so they never clash with Zin's or Joshua's):
three PNG charts + ONE self-contained HTML report (jayden_fraud_report.html) (charts are embedded,
so the file can be e-mailed or opened from anywhere). The CLI opens it in your browser.

Run from the repo root (no other analytics file is needed):
    python -m src.analytics.jayden_analytics               # run + open the report in the browser
    python -m src.analytics.jayden_analytics --no-open     # run only
Prefect flow for the same analysis:  python -m src.analytics.jayden_flow

From other code (e.g. the ETL pipeline) - never opens a browser unless asked:
    from src.analytics.jayden_analytics import run_jayden_analytics
    result = run_jayden_analytics()                        # result["report_path"], result["findings"]

Configuration (never hard-coded): DB_HOST / DB_USER / DB_PASSWORD / DB_NAME from .env, through
src.db.load_rds.get_engine() (the team's one place that knows how to connect to RDS).
Requires: pandas, sqlalchemy, pymysql, matplotlib, seaborn. RDS must run MySQL 8+ (window function in Q3).

Note to team members: the extra JSON file is NOT NEEDED as far as I can personally tell. It is however, quite neat, so im planning on keeping it.
"""
from __future__ import annotations

import argparse
import base64
import functools
import html
import logging
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # render to files: no display needed (Prefect worker, ETL server)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

log = logging.getLogger(__name__)

REPORT_DIR = Path("reports/jayden")
REPORT_NAME = "jayden_fraud_report.html"   # Joshua already uses trust_safety_report.html; Zin zin_fraud_insights.html

# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------
# Q1: bands in SGD. Edges sit near the octiles of the base data.
SPEND_EDGES = (25, 75, 150, 250, 500, 1000)
SPEND_LABELS = ["<25", "25-75", "75-150", "150-250", "250-500", "500-1000", "1000+"]
SPEND_ORDER = SPEND_LABELS + ["Unknown"]
# order value / the customer's usual order (total_payment_last_50days / num_orders_last_50days)
RATIO_EDGES = (0.25, 0.75, 1.25, 2, 4)
RATIO_LABELS = ["<0.25x", "0.25-0.75x", "0.75-1.25x", "1.25-2x", "2-4x", "4x+"]
RATIO_ORDER = RATIO_LABELS + ["Unknown"]
REGULAR_MIN_ORDERS = 10   # "usual order size" is only reliable for customers with this many recent orders
REGULAR = f"Regular buyers ({REGULAR_MIN_ORDERS}+ orders in 50 days)"
OCCASIONAL = f"Occasional buyers (1-{REGULAR_MIN_ORDERS - 1} orders)"
NO_RECENT = "No recent orders"
# Q3: same-day orders by one customer
VELOCITY_ORDER = ["1", "2", "3", "4-5", "6+"]

MIN_CELL_ORDERS = 100     # smaller cells are not charted / quoted (rates too noisy)

BLUE, ORANGE, INK, MUTED, GRID, GRAY = "#257de0", "#f47230", "#191919", "#666666", "#e8e8e8", "#9c9c9c"


_TIMINGS: dict[str, float] = {}   # seconds per step of the current run (shown in the report and the logs)


# Business framing shown in the report (PBI-23: purpose + business question; PBI-24: interpretation in business terms)
BUSINESS = {
    "q1": {"title": "Q1  Customer spend profile",
           "question": "Can analysts spot risky orders from who the customer is and what they normally spend, before the order is processed?",
           "purpose": "Compare fraud rates across customers' 50-day spend tiers, and for orders that are much larger than that customer's usual order.",
           "action": "Prioritise manual review for low-spend accounts and for orders far above a regular buyer's usual size; "
                     "a relative rule ('2x the customer's norm') is fairer to big spenders than one fixed order-value cut-off."},
    "q2": {"title": "Q2  Where the money goes: fraud loss vs refunds",
           "question": "Which countries lose the most money to fraud, and how does that compare with what is paid out in refunds?",
           "purpose": "Quantify, per country, the order value (GMV) lost to fraud, the refund payouts, and how fraud relates to refunded and never-refunded orders.",
           "action": "Target fraud-prevention effort and budget at the countries with the highest fraud share of GMV, and track fraud loss "
                     "separately from refund cost, since they behave differently."},
    "q3": {"title": "Q3  Same-day order velocity",
           "question": "Is a customer placing several orders on the same day a warning sign, and in which countries?",
           "purpose": "Group orders by how many orders the same customer placed on the same date and compare fraud rates, per country.",
           "action": "Add a velocity check (flag a customer's 2nd-3rd order in a day for review), tuned per country, and review the heaviest buyers separately."},
}
HISTORY_FILE = "run_history.json"


class AnalyticsError(RuntimeError):
    """A query or the data scope check failed; the message says which and what to try."""


# ---------------------------------------------------------------------------------------------
# Database access (self-contained: no shared analytics utility file)
# ---------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _default_engine():
    """One shared engine (connection pool) per process, built from .env by the team's get_engine()."""
    try:
        from src.db.load_rds import get_engine
        return get_engine()
    except SystemExit as exc:  # get_engine() exits with a message when .env is incomplete
        raise AnalyticsError(f"Database configuration incomplete: {exc}") from exc


def _hint(exc: BaseException) -> str:
    name, msg = type(exc).__name__, str(exc)
    if "OperationalError" in name or "Can't connect" in msg or "timed out" in msg or "Lost connection" in msg:
        return ("cannot reach RDS: check DB_HOST / DB_USER / DB_PASSWORD in .env, that the RDS instance is running "
                "(AWS Learner Lab started) and that its security group allows this computer")
    if "ProgrammingError" in name or "doesn't exist" in msg or "Unknown column" in msg:
        return "a table or column is missing: run src/db/schema.sql and load a batch first (python -m src.db.load_rds)"
    if "syntax" in msg.lower() and "OVER" in msg.upper():
        return "this query needs MySQL 8+ (window functions)"
    return ""


def _query(sql: str, name: str, engine: Any = None) -> pd.DataFrame:
    """Run one read-only SQL query and return its (small) result. Failures name the query and give a hint."""
    from sqlalchemy import text  # imported here so the module can be imported without a database driver
    eng = engine or _default_engine()
    t0 = time.time()
    try:
        with eng.connect() as conn:
            df = pd.read_sql(text(sql), con=conn)
    except Exception as exc:  # noqa: BLE001
        hint = _hint(exc)
        raise AnalyticsError(f"Query '{name}' failed: {type(exc).__name__}: {exc}" + (f"  Hint: {hint}" if hint else "")) from exc
    secs = time.time() - t0
    _TIMINGS[name] = round(secs, 1)
    log.info("%s: %s rows back from RDS in %.1fs", name, f"{len(df):,}", secs)
    return df


def _num(df: pd.DataFrame, ints: tuple[str, ...] = (), floats: tuple[str, ...] = ()) -> pd.DataFrame:
    """MySQL SUM()/AVG() come back as DECIMAL (object): turn them into proper int / float columns."""
    for c in ints:
        df[c] = pd.to_numeric(df[c]).fillna(0).astype("int64")
    for c in floats:
        df[c] = pd.to_numeric(df[c]).fillna(0.0).astype("float64")
    return df


def _case_bands(expr: str, edges: tuple, labels: list[str], null_label: str = "Unknown") -> str:
    """SQL CASE that puts `expr` into bands: below edges[0] -> labels[0], ..., last label above the last edge."""
    whens = [f"WHEN {expr} IS NULL THEN '{null_label}'"]
    whens += [f"WHEN {expr} < {e} THEN '{lab}'" for e, lab in zip(edges, labels)]
    return "CASE " + " ".join(whens) + f" ELSE '{labels[len(edges)]}' END"


_JOIN = """FROM labels l
        INNER JOIN orders o ON o.country_code = l.country_code AND o.order_id = l.order_id"""
_JOIN_CUSTOMERS = "LEFT JOIN customers c ON c.customer_id = l.customer_id"


# ---------------------------------------------------------------------------------------------
# Quick scope check (labels only, no join: sub-second) - used by the flow before the real work
# ---------------------------------------------------------------------------------------------
def quick_scope(engine: Any = None) -> pd.DataFrame:
    """Labelled orders and fraud per batch_tag, straight from the labels table."""
    df = _num(_query("SELECT batch_tag, COUNT(*) AS labelled_orders, SUM(is_fraud) AS fraud_orders "
                     "FROM labels GROUP BY batch_tag ORDER BY batch_tag", "Scope check", engine),
              ints=("labelled_orders", "fraud_orders"))
    if df.empty:
        raise AnalyticsError("RDS has no labels. Load a batch first: python -m src.db.load_rds")
    return df


def fetch_etl_batches(engine: Any = None) -> pd.DataFrame:
    """ETL audit trail (newest first). Missing table is not fatal: the report just omits it."""
    try:
        return _query("SELECT id, batch_tag, loaded_at, customers_rows, orders_rows, labels_rows "
                      "FROM etl_batches ORDER BY loaded_at DESC, id DESC LIMIT 10", "ETL batch log", engine)
    except AnalyticsError as exc:
        log.warning("%s - report will not show the ETL batch log", exc)
        return pd.DataFrame(columns=["id", "batch_tag", "loaded_at", "customers_rows", "orders_rows", "labels_rows"])


# ---------------------------------------------------------------------------------------------
# Q2 + coverage  Where the money goes  (ONE scan of labels x orders; both tables are rolled up from it)
# ---------------------------------------------------------------------------------------------
def query_money_flow_and_coverage(engine: Any = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One query grouped by batch_tag x country. Returns (coverage per batch, Q2 money flow per country)."""
    sql = f"""
        SELECT l.batch_tag, l.country_code,
               COUNT(*) AS orders,
               SUM(l.is_fraud) AS fraud_orders,
               SUM(COALESCE(o.order_value, 0)) AS gmv_sgd,
               SUM(CASE WHEN l.is_fraud = 1 THEN COALESCE(o.order_value, 0) ELSE 0 END) AS fraud_gmv_sgd,
               SUM(COALESCE(o.refund_value, 0)) AS refund_sgd,
               SUM(CASE WHEN COALESCE(o.refund_value, 0) > 0 THEN 1 ELSE 0 END) AS refunded_orders,
               SUM(CASE WHEN COALESCE(o.refund_value, 0) > 0 AND l.is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_refunded_orders,
               SUM(CASE WHEN COALESCE(o.refund_value, 0) = 0 THEN l.is_fraud ELSE 0 END) AS fraud_unrefunded_orders,
               SUM(CASE WHEN o.order_date IS NULL THEN 1 ELSE 0 END) AS undated_orders,
               MIN(o.order_date) AS first_order_date,
               MAX(o.order_date) AS last_order_date
        {_JOIN}
        GROUP BY l.batch_tag, l.country_code
    """
    raw = _num(_query(sql, "Q2 + coverage (one scan)", engine),
               ints=("orders", "fraud_orders", "refunded_orders", "fraud_refunded_orders", "fraud_unrefunded_orders", "undated_orders"),
               floats=("gmv_sgd", "fraud_gmv_sgd", "refund_sgd"))
    if raw.empty or raw["orders"].sum() == 0:
        raise AnalyticsError("RDS has no labelled orders (labels joined to orders is empty). "
                             "Load a batch first: python -m src.db.load_rds")
    coverage = raw.groupby("batch_tag", as_index=False).agg(
        labelled_orders=("orders", "sum"), fraud_orders=("fraud_orders", "sum"), first_order_date=("first_order_date", "min"),
        last_order_date=("last_order_date", "max"), undated_orders=("undated_orders", "sum")).sort_values("batch_tag").reset_index(drop=True)

    sums = ["orders", "fraud_orders", "gmv_sgd", "fraud_gmv_sgd", "refund_sgd", "refunded_orders", "fraud_refunded_orders", "fraud_unrefunded_orders"]
    df = raw.groupby("country_code", as_index=False)[sums].sum()
    df["unrefunded_orders"] = df["orders"] - df["refunded_orders"]
    df["fraud_pct_of_gmv"] = 100.0 * df["fraud_gmv_sgd"] / df["gmv_sgd"].where(df["gmv_sgd"] > 0)
    df["refund_pct_of_gmv"] = 100.0 * df["refund_sgd"] / df["gmv_sgd"].where(df["gmv_sgd"] > 0)
    df["refund_to_fraud_ratio"] = df["refund_sgd"] / df["fraud_gmv_sgd"].where(df["fraud_gmv_sgd"] > 0)
    df["refunded_orders_pct"] = 100.0 * df["refunded_orders"] / df["orders"]
    df["fraud_rate_all_pct"] = 100.0 * df["fraud_orders"] / df["orders"]
    df["fraud_rate_unrefunded_pct"] = 100.0 * df["fraud_unrefunded_orders"] / df["unrefunded_orders"].where(df["unrefunded_orders"] > 0)
    return coverage, df.sort_values("fraud_pct_of_gmv", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Q1  Customer spend profile  (ONE scan; the spend tiers are rolled up from the same result)
# ---------------------------------------------------------------------------------------------
def query_1_spend_profile(engine: Any = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Q1a: fraud by the customer's 50-day spend tier.  Q1b: fraud by order value vs the customer's usual order."""
    sql = f"""
        SELECT {_case_bands("x.spend", SPEND_EDGES, SPEND_LABELS)} AS spend_tier,
               {_case_bands("x.ratio", RATIO_EDGES, RATIO_LABELS)} AS vs_usual,
               CASE WHEN x.recent_orders IS NULL THEN 'Unknown'
                    WHEN x.recent_orders >= {REGULAR_MIN_ORDERS} THEN '{REGULAR}'
                    WHEN x.recent_orders >= 1 THEN '{OCCASIONAL}'
                    ELSE '{NO_RECENT}' END AS buyer_type,
               COUNT(*) AS orders,
               SUM(x.is_fraud) AS fraud_orders,
               SUM(x.fraud_gmv) AS fraud_gmv_sgd
        FROM (
            SELECT l.is_fraud AS is_fraud,
                   CASE WHEN l.is_fraud = 1 THEN COALESCE(o.order_value, 0) ELSE 0 END AS fraud_gmv,
                   c.total_payment_last_50days AS spend,
                   c.num_orders_last_50days AS recent_orders,
                   CASE WHEN c.num_orders_last_50days > 0 AND c.total_payment_last_50days > 0
                         AND o.order_value IS NOT NULL
                        THEN o.order_value * c.num_orders_last_50days / c.total_payment_last_50days
                   END AS ratio
            {_JOIN}
            {_JOIN_CUSTOMERS}
        ) x
        GROUP BY spend_tier, vs_usual, buyer_type
    """
    raw = _num(_query(sql, "Q1 spend profile (one scan)", engine), ints=("orders", "fraud_orders"), floats=("fraud_gmv_sgd",))

    tiers = raw.groupby("spend_tier", as_index=False)[["orders", "fraud_orders", "fraud_gmv_sgd"]].sum()
    tiers["spend_tier"] = pd.Categorical(tiers["spend_tier"], SPEND_ORDER, ordered=True)
    tiers = tiers.sort_values("spend_tier").reset_index(drop=True)
    base = tiers["fraud_orders"].sum() / tiers["orders"].sum()
    tiers["fraud_rate_pct"] = 100.0 * tiers["fraud_orders"] / tiers["orders"]
    tiers["lift"] = tiers["fraud_rate_pct"] / 100.0 / base
    tiers["share_of_orders_pct"] = 100.0 * tiers["orders"] / tiers["orders"].sum()
    tiers["share_of_fraud_pct"] = 100.0 * tiers["fraud_orders"] / tiers["fraud_orders"].sum()

    vs = raw.groupby(["vs_usual", "buyer_type"], as_index=False)[["orders", "fraud_orders"]].sum()
    vs["vs_usual"] = pd.Categorical(vs["vs_usual"], RATIO_ORDER, ordered=True)
    vs = vs.sort_values(["buyer_type", "vs_usual"]).reset_index(drop=True)
    vs["fraud_rate_pct"] = 100.0 * vs["fraud_orders"] / vs["orders"]
    return tiers, vs


# ---------------------------------------------------------------------------------------------
# Q3  Same-day order velocity
# ---------------------------------------------------------------------------------------------
def query_3_same_day_velocity(engine: Any = None) -> pd.DataFrame:
    """Fraud by how many orders the same customer placed on the same day, per country."""
    sql = f"""
        SELECT x.country_code,
               CASE WHEN x.n_same_day = 1 THEN '1' WHEN x.n_same_day = 2 THEN '2' WHEN x.n_same_day = 3 THEN '3'
                    WHEN x.n_same_day <= 5 THEN '4-5' ELSE '6+' END AS same_day_orders,
               COUNT(*) AS orders,
               SUM(x.is_fraud) AS fraud_orders
        FROM (
            SELECT l.country_code AS country_code,
                   l.is_fraud AS is_fraud,
                   COUNT(*) OVER (PARTITION BY l.country_code, l.customer_id, o.order_date) AS n_same_day
            {_JOIN}
            WHERE o.order_date IS NOT NULL
        ) x
        GROUP BY x.country_code, same_day_orders
    """
    df = _num(_query(sql, "Q3 same-day velocity", engine), ints=("orders", "fraud_orders"))
    df["same_day_orders"] = pd.Categorical(df["same_day_orders"], VELOCITY_ORDER, ordered=True)
    df = df.sort_values(["country_code", "same_day_orders"]).reset_index(drop=True)
    df["fraud_rate_pct"] = 100.0 * df["fraud_orders"] / df["orders"]
    single = df.loc[df["same_day_orders"] == "1"].set_index("country_code")["fraud_rate_pct"]
    df["lift_vs_single"] = df["fraud_rate_pct"] / df["country_code"].map(single).where(lambda s: s > 0)
    return df


def velocity_overall(q3: pd.DataFrame) -> pd.DataFrame:
    """Q3 summed over countries (one row per velocity band)."""
    o = q3.groupby("same_day_orders", observed=True)[["orders", "fraud_orders"]].sum()
    o["fraud_rate_pct"] = 100.0 * o["fraud_orders"] / o["orders"]
    return o


def check_full_scope(coverage: pd.DataFrame, q1_tiers: pd.DataFrame, q2: pd.DataFrame, q3: pd.DataFrame) -> dict:
    """Every analysis must cover every labelled order in RDS (history + all batches). Raise if a query did not."""
    total = int(coverage["labelled_orders"].sum())
    dated = total - int(coverage["undated_orders"].sum())
    got = {"Q1": int(q1_tiers["orders"].sum()), "Q2": int(q2["orders"].sum()), "Q3": int(q3["orders"].sum())}
    expected = {"Q1": total, "Q2": total, "Q3": dated}   # Q3 needs an order date to define "same day"
    bad = {k: (got[k], expected[k]) for k in got if got[k] != expected[k]}
    if bad:
        raise AnalyticsError("Scope check failed - an analysis did not cover the entire dataset "
                             "(analysed, expected): " + ", ".join(f"{k} {a:,} vs {b:,}" for k, (a, b) in bad.items()))
    return {"labelled_orders": total, "q3_orders": dated, "undated_orders": total - dated,
            "batches": coverage["batch_tag"].astype(str).tolist()}


# ---------------------------------------------------------------------------------------------
# Findings (computed from the data, so they stay true after every new batch)
# ---------------------------------------------------------------------------------------------
def build_findings(q1_tiers: pd.DataFrame, q1_vs: pd.DataFrame, q2: pd.DataFrame, q3: pd.DataFrame) -> dict[str, list[str]]:
    f: dict[str, list[str]] = {"q1": [], "q2": [], "q3": []}

    # ---- Q1
    t = q1_tiers[(q1_tiers["spend_tier"].astype(str) != "Unknown") & (q1_tiers["orders"] >= MIN_CELL_ORDERS)]
    if len(t) >= 2 and t.iloc[-1]["fraud_rate_pct"] > 0:
        lo, hi = t.iloc[0], t.iloc[-1]
        f["q1"].append(
            f"Spend level: customers whose 50-day spend is {lo['spend_tier']} SGD are "
            f"{lo['fraud_rate_pct']:.0f}% fraud, against {hi['fraud_rate_pct']:.0f}% for {hi['spend_tier']} SGD "
            f"({lo['fraud_rate_pct'] / hi['fraud_rate_pct']:.1f}x). The lowest tier is {lo['share_of_orders_pct']:.0f}% of orders "
            f"but {lo['share_of_fraud_pct']:.0f}% of all fraud.")
    reg = q1_vs[(q1_vs["buyer_type"] == REGULAR) & (q1_vs["vs_usual"].astype(str) != "Unknown")]
    if not reg.empty:
        big = reg[reg["vs_usual"].astype(str).isin(["2-4x", "4x+"])]
        small = reg[reg["vs_usual"].astype(str).isin(["<0.25x", "0.25-0.75x"])]
        if big["orders"].sum() >= MIN_CELL_ORDERS and small["orders"].sum() >= MIN_CELL_ORDERS:
            rb = 100.0 * big["fraud_orders"].sum() / big["orders"].sum()
            rs = 100.0 * small["fraud_orders"].sum() / small["orders"].sum()
            f["q1"].append(
                f"Out-of-character orders: among regular buyers, an order 2x or more their usual size is {rb:.0f}% fraud "
                f"({big['orders'].sum():,} orders), versus {rs:.0f}% when it is below 0.75x their usual size. "
                f"Absolute order value hides this: SGD 20 is routine for one customer and extreme for another.")

    # ---- Q2
    q2v = q2[q2["fraud_gmv_sgd"] > 0]
    if len(q2v) >= 2:
        hi_r, lo_r = q2v.loc[q2v["refund_to_fraud_ratio"].idxmax()], q2v.loc[q2v["refund_to_fraud_ratio"].idxmin()]
        f["q2"].append(
            f"Refunds vs fraud: refund payouts are {hi_r['refund_to_fraud_ratio']:.1f}x the fraud loss in {hi_r['country_code']} "
            f"but only {lo_r['refund_to_fraud_ratio']:.1f}x in {lo_r['country_code']}. Fraud takes {q2['fraud_pct_of_gmv'].max():.0f}% "
            f"of GMV in {q2.iloc[0]['country_code']}, against {q2['fraud_pct_of_gmv'].min():.0f}% in {q2.iloc[-1]['country_code']}.")
    tot = q2[["orders", "fraud_orders", "refunded_orders", "fraud_refunded_orders", "unrefunded_orders", "fraud_unrefunded_orders"]].sum()
    if tot["fraud_orders"] and tot["unrefunded_orders"]:
        share_unref = 100.0 * tot["fraud_unrefunded_orders"] / tot["fraud_orders"]
        refunded_pct = 100.0 * tot["refunded_orders"] / tot["orders"]
        who = ("none of the" if tot["fraud_refunded_orders"] == 0 else f"only {share_unref:.1f}% of the")
        f["q2"].append(
            f"Fraud and refunds barely overlap: {who} {int(tot['fraud_orders']):,} fraud orders carry a refund, while {refunded_pct:.0f}% of "
            f"all orders are refunded. Among never-refunded orders the fraud rate is "
            f"{100.0 * tot['fraud_unrefunded_orders'] / tot['unrefunded_orders']:.0f}%, versus {100.0 * tot['fraud_orders'] / tot['orders']:.0f}% over all orders. "
            f"A refund is only known after an order is processed, so this describes the money lost, it is not a rule analysts can apply at review time.")

    # ---- Q3
    ov = velocity_overall(q3)
    if "1" in ov.index and ov.loc["1", "orders"] >= MIN_CELL_ORDERS and ov.loc["1", "fraud_rate_pct"] > 0:
        multi = ov.loc[[b for b in ("2", "3", "4-5") if b in ov.index]]
        if not multi.empty and multi["orders"].sum() >= MIN_CELL_ORDERS:
            r1 = ov.loc["1", "fraud_rate_pct"]
            rm = 100.0 * multi["fraud_orders"].sum() / multi["orders"].sum()
            cells = q3[q3["same_day_orders"].astype(str).isin(["2", "3", "4-5"]) & (q3["orders"] >= MIN_CELL_ORDERS)].dropna(subset=["lift_vs_single"])
            text = (f"Velocity: customers placing 2-5 orders on one day are {rm:.0f}% fraud ({multi['orders'].sum():,} orders), "
                    f"against {r1:.0f}% for a single order that day ({rm / r1:.1f}x).")
            if not cells.empty:
                b = cells.loc[cells["lift_vs_single"].idxmax()]
                text += (f" The effect is strongest in {b['country_code']} ({b['same_day_orders']} orders a day: "
                         f"{b['fraud_rate_pct']:.0f}% fraud, {b['lift_vs_single']:.1f}x that country's single-order rate).")
            f["q3"].append(text)
        if "6+" in ov.index and ov.loc["6+", "orders"] >= MIN_CELL_ORDERS:
            f["q3"].append(
                f"Check the heaviest buyers separately: customers with 6+ orders on one day ({int(ov.loc['6+', 'orders']):,} orders) are "
                f"{ov.loc['6+', 'fraud_rate_pct']:.0f}% fraud, so a velocity rule should be tuned per band, not assumed to rise with volume.")
    return f


# ---------------------------------------------------------------------------------------------
# Charts (dataviz conventions: one axis, fixed hues, thin marks, quiet grid, text in neutral ink)
# ---------------------------------------------------------------------------------------------
def _style() -> None:
    sns.set_theme(style="white")
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c9c9",
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.titlecolor": INK, "axes.titleweight": "regular", "axes.titlesize": 12, "axes.titlelocation": "left",
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "font.size": 10, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def _placeholder(ax, text: str = "No data") -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, color=MUTED)
    ax.set_axis_off()


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def chart_1(tiers: pd.DataFrame, vs: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    d = tiers[(tiers["spend_tier"].astype(str) != "Unknown") & (tiers["orders"] >= MIN_CELL_ORDERS)]
    avg = 100.0 * tiers["fraud_orders"].sum() / tiers["orders"].sum()
    ax = axes[0]
    if d.empty:
        _placeholder(ax)
    else:
        x = np.arange(len(d))
        ax.bar(x, d["fraud_rate_pct"], color=BLUE, width=0.62, edgecolor="white", linewidth=1.5)
        ax.axhline(avg, color=GRAY, linestyle="--", linewidth=1)
        ax.text(len(d) - 0.55, avg + 0.6, f"average {avg:.1f}%", ha="right", va="bottom", color=MUTED, fontsize=9)
        for i in (0, len(d) - 1):
            ax.annotate(f"{d['fraud_rate_pct'].iloc[i]:.0f}%", (x[i], d["fraud_rate_pct"].iloc[i]), xytext=(0, 4),
                        textcoords="offset points", ha="center", color=INK, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(d["spend_tier"].astype(str))
        ax.set_xlabel("Customer spend in the last 50 days (SGD)")
        ax.set_ylabel("Fraud rate (%)")
        ax.grid(axis="x", visible=False)
    ax.set_title("Q1a  Fraud rate by customer spend tier")

    ax = axes[1]
    plotted = False
    for buyer, colour in ((REGULAR, BLUE), (OCCASIONAL, ORANGE)):
        sub = vs[(vs["buyer_type"] == buyer) & (vs["vs_usual"].astype(str) != "Unknown")]
        s = pd.Series(sub["fraud_rate_pct"].where(sub["orders"] >= MIN_CELL_ORDERS).values, index=sub["vs_usual"].astype(str).values)
        s = s.reindex(RATIO_LABELS)
        if s.notna().sum() < 2:
            continue
        plotted = True
        xs = np.arange(len(RATIO_LABELS))
        ax.plot(xs, s.values, color=colour, linewidth=2, marker="o", markersize=6, markeredgecolor="white",
                markeredgewidth=1.2, label=buyer)
        last = s.last_valid_index()
        ax.annotate(f"{s[last]:.0f}%", (RATIO_LABELS.index(last), s[last]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=10)
    if plotted:
        ax.axhline(avg, color=GRAY, linestyle="--", linewidth=1)
        ax.set_xticks(np.arange(len(RATIO_LABELS)))
        ax.set_xticklabels(RATIO_LABELS)
        ax.set_xlim(-0.3, len(RATIO_LABELS) - 0.4)
        ax.set_xlabel("Order value vs this customer's usual order")
        ax.set_ylabel("Fraud rate (%)")
        ax.legend(frameon=False, loc="upper left", fontsize=9)
        ax.grid(axis="x", visible=False)
    else:
        _placeholder(ax)
    ax.set_title("Q1b  Fraud rate when an order is larger than usual")
    return _save(fig, path)


def chart_2(q2: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    if q2.empty:
        for ax in axes:
            _placeholder(ax)
        return _save(fig, path)
    countries = q2["country_code"].tolist()
    x = np.arange(len(countries))
    w = 0.38
    ax = axes[0]
    b1 = ax.bar(x - w / 2, q2["fraud_pct_of_gmv"].fillna(0), w, color=ORANGE, edgecolor="white", linewidth=1.5, label="Lost to fraud")
    b2 = ax.bar(x + w / 2, q2["refund_pct_of_gmv"].fillna(0), w, color=BLUE, edgecolor="white", linewidth=1.5, label="Paid out in refunds")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.0f%%", padding=2, fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(countries)
    ax.set_ylabel("% of GMV (order value)")
    ax.set_xlabel("Country (sorted by fraud loss)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.grid(axis="x", visible=False)
    ax.set_title("Q2a  Money lost to fraud vs paid out in refunds")

    ax = axes[1]
    y = np.arange(len(countries))
    h = 0.38
    c1 = ax.barh(y - h / 2, q2["fraud_rate_all_pct"].fillna(0), h, color=BLUE, edgecolor="white", linewidth=1.5, label="All orders")
    c2 = ax.barh(y + h / 2, q2["fraud_rate_unrefunded_pct"].fillna(0), h, color=ORANGE, edgecolor="white", linewidth=1.5,
                 label="Orders that were never refunded")
    for bars in (c1, c2):
        ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(countries)
    ax.invert_yaxis()
    ax.set_xlabel("Fraud rate (%)")
    ax.set_xlim(0, max(q2["fraud_rate_unrefunded_pct"].max(), q2["fraud_rate_all_pct"].max()) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_title("Q2b  Fraud rate: all orders vs never-refunded orders")
    return _save(fig, path)


def chart_3(q3: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})
    ov = velocity_overall(q3)
    ov = ov[ov["orders"] >= MIN_CELL_ORDERS] if not ov.empty else ov
    ax = axes[0]
    if ov.empty:
        _placeholder(ax)
    else:
        x = np.arange(len(ov))
        ax.bar(x, ov["fraud_rate_pct"], color=BLUE, width=0.62, edgecolor="white", linewidth=1.5)
        ax.bar_label(ax.containers[0], fmt="%.0f%%", padding=2, fontsize=9, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b}\n{int(n):,} orders" for b, n in zip(ov.index.astype(str), ov["orders"])], fontsize=9)
        ax.set_xlabel("Orders placed by the same customer on the same day")
        ax.set_ylabel("Fraud rate (%)")
        ax.grid(axis="x", visible=False)
    ax.set_title("Q3a  Fraud rate by same-day order count")

    ax = axes[1]
    cells = q3[(q3["same_day_orders"].astype(str) != "1") & (q3["orders"] >= MIN_CELL_ORDERS)].dropna(subset=["lift_vs_single"])
    if cells.empty:
        _placeholder(ax)
    else:
        lift = cells.assign(same_day_orders=cells["same_day_orders"].astype(str)).pivot(
            index="country_code", columns="same_day_orders", values="lift_vs_single").reindex(columns=VELOCITY_ORDER[1:])
        lift = lift.dropna(axis=1, how="all").astype(float)
        labels = lift.apply(lambda col: col.map(lambda v: "" if pd.isna(v) else f"{v:.1f}x"))
        cmap = LinearSegmentedColormap.from_list("below_above", [BLUE, "#f2f2f2", ORANGE])
        sns.heatmap(lift, ax=ax, cmap=cmap, center=1.0, vmin=0.2, vmax=2.8, annot=labels.values, fmt="",
                    linewidths=2, linecolor="white", cbar_kws={"label": "Fraud rate vs the country's single-order rate (1.0x = same)"},
                    annot_kws={"fontsize": 10, "color": INK})
        ax.set_xlabel("Orders placed by the same customer on the same day")
        ax.set_ylabel("")
        ax.grid(False)
    ax.set_title("Q3b  Same-day velocity risk by country (blank = too few orders)")
    return _save(fig, path)


def generate_charts(q1_tiers, q1_vs, q2, q3, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    _style()
    return {"q1": chart_1(q1_tiers, q1_vs, out_dir / "jayden_q1_spend_profile.png"),
            "q2": chart_2(q2, out_dir / "jayden_q2_money_flow.png"),
            "q3": chart_3(q3, out_dir / "jayden_q3_same_day_velocity.png")}


# ---------------------------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------------------------
def _img(path: Path, alt: str) -> str:
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode("ascii")}">'


def _table(df: pd.DataFrame, ints: tuple[str, ...] = (), dec: dict[str, int] | None = None) -> str:
    out = df.copy()
    for c in ints:
        out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
    for c, nd in (dec or {}).items():
        out[c] = out[c].map(lambda v, nd=nd: "" if pd.isna(v) else f"{v:,.{nd}f}")
    return out.to_html(index=False, border=0, classes="tbl", na_rep="")


def _biz(q: str) -> str:
    b = BUSINESS[q]
    return (f"<p><b>Business question:</b> {html.escape(b['question'])}<br><b>What this analysis does:</b> {html.escape(b['purpose'])}<br>"
            f"<b>What to do with it:</b> {html.escape(b['action'])}</p>")


def write_report(path: Path, charts: dict[str, Path], tables: dict[str, pd.DataFrame], findings: dict[str, list[str]],
                 scope: dict, batches: pd.DataFrame) -> Path:
    li = lambda items: "".join(f"<li>{html.escape(x)}</li>" for x in items) or "<li>Not enough data yet.</li>"
    cov, q1t, q1v, q2, q3 = (tables[k] for k in ("coverage", "q1_tiers", "q1_vs", "q2", "q3"))
    tiers_view = q1t.assign(spend_tier=q1t["spend_tier"].astype(str))[
        ["spend_tier", "orders", "fraud_orders", "fraud_rate_pct", "lift", "share_of_orders_pct", "share_of_fraud_pct", "fraud_gmv_sgd"]]
    vs_view = q1v.assign(vs_usual=q1v["vs_usual"].astype(str))[["buyer_type", "vs_usual", "orders", "fraud_orders", "fraud_rate_pct"]]
    q2_view = q2[["country_code", "orders", "gmv_sgd", "fraud_gmv_sgd", "fraud_pct_of_gmv", "refund_sgd", "refund_pct_of_gmv",
                  "refund_to_fraud_ratio", "refunded_orders_pct", "fraud_rate_all_pct", "fraud_rate_unrefunded_pct"]]
    q3_view = q3.assign(same_day_orders=q3["same_day_orders"].astype(str))[
        ["country_code", "same_day_orders", "orders", "fraud_orders", "fraud_rate_pct", "lift_vs_single"]]
    batch_note = (f"<p class='meta'>Batches in scope: {html.escape(', '.join(scope['batches']))}. "
                  f"Every analysis was checked to cover all {scope['labelled_orders']:,} labelled orders"
                  + (f" (Q3 uses the {scope['q3_orders']:,} with an order date)." if scope["undated_orders"] else ".") + "</p>")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SP-buy Trust &amp; Safety analytics (Jayden)</title>
<style>
 body {{ font-family: Segoe UI, Arial, sans-serif; margin: 28px auto; max-width: 1150px; padding: 0 16px; color: #191919; line-height: 1.5; }}
 h1, h2 {{ color: #1b365d; }} h2 {{ margin-top: 38px; border-bottom: 2px solid #e3e8ef; padding-bottom: 4px; }} h3 {{ margin-bottom: 4px; }}
 .meta {{ color: #555; font-size: 14px; }} .note {{ color: #555; font-size: 13px; }}
 .box {{ background: #f4f7fb; border-left: 4px solid #257de0; padding: 4px 20px; margin: 16px 0; }}
 table.tbl {{ border-collapse: collapse; font-size: 13px; margin: 8px 0 18px; }}
 .tbl th, .tbl td {{ border: 1px solid #d5dbe3; padding: 4px 10px; text-align: right; }} .tbl th {{ background: #eef2f7; }}
 .tbl td:first-child, .tbl th:first-child {{ text-align: left; }}
 img {{ max-width: 100%; border: 1px solid #e3e3e3; margin: 8px 0 12px; }}
</style></head><body>
<h1>SP-buy Trust &amp; Safety: fraud analytics (Jayden)</h1>
<p class="meta">Generated {datetime.now():%Y-%m-%d %H:%M:%S} &middot; scope: <b>entire dataset</b> (history + all ETL batches in RDS) &middot;
{scope['labelled_orders']:,} labelled orders, {int(cov['fraud_orders'].sum()):,} fraud ({100.0 * cov['fraud_orders'].sum() / cov['labelled_orders'].sum():.2f}%).</p>
{batch_note}
<p class="meta">{html.escape(scope['since_previous']['text'])}</p>
<p class="meta">Run time: <b>{scope['seconds_so_far']}s</b> before writing this file ({', '.join(f"{html.escape(k)} {v}s" for k, v in scope['timings'].items())}).
Only three heavy queries hit the database (one per question), all aggregated inside RDS.</p>

<div class="box"><h3>Key findings</h3>
<p><b>Q1 Customer spend profile</b></p><ul>{li(findings['q1'])}</ul>
<p><b>Q2 Where the money goes</b></p><ul>{li(findings['q2'])}</ul>
<p><b>Q3 Same-day order velocity</b></p><ul>{li(findings['q3'])}</ul></div>

<h2>{BUSINESS['q1']['title']}</h2>
{_biz('q1')}
<p class="note">A customer's 50-day spend and their usual order size are known when an order arrives, so both can be used at review time.
The "usual order" is 50-day spend divided by 50-day order count; it is only reliable for regular buyers, so occasional buyers are shown separately.</p>
{_img(charts['q1'], 'Customer spend profile')}
{_table(tiers_view, ints=('orders', 'fraud_orders'), dec={'fraud_rate_pct': 1, 'lift': 2, 'share_of_orders_pct': 1, 'share_of_fraud_pct': 1, 'fraud_gmv_sgd': 0})}
{_table(vs_view, ints=('orders', 'fraud_orders'), dec={'fraud_rate_pct': 1})}

<h2>{BUSINESS['q2']['title']}</h2>
{_biz('q2')}
<p class="note">GMV = total order value. Fraud loss = value of orders labelled fraud. Refunds = refund_value paid out.
Refund information only exists after an order is processed (it is excluded from the models for that reason), so this view is about cost, not about review rules.</p>
{_img(charts['q2'], 'Money lost to fraud vs refunds')}
{_table(q2_view, ints=('orders',), dec={'gmv_sgd': 0, 'fraud_gmv_sgd': 0, 'fraud_pct_of_gmv': 1, 'refund_sgd': 0, 'refund_pct_of_gmv': 1,
                                       'refund_to_fraud_ratio': 2, 'refunded_orders_pct': 1, 'fraud_rate_all_pct': 1, 'fraud_rate_unrefunded_pct': 1})}

<h2>{BUSINESS['q3']['title']}</h2>
{_biz('q3')}
<p class="note">Orders are grouped by how many orders the same customer placed on the same calendar date (the data holds dates, not times).
Lift compares each country's rate with its own single-order rate, because countries differ a lot in base fraud rate. Cells under {MIN_CELL_ORDERS} orders are not charted.</p>
{_img(charts['q3'], 'Same-day velocity')}
{_table(q3_view, ints=('orders', 'fraud_orders'), dec={'fraud_rate_pct': 1, 'lift_vs_single': 2})}

<h2>Data coverage</h2>
{_table(cov.assign(batch_tag=cov['batch_tag'].astype(str)), ints=('labelled_orders', 'fraud_orders', 'undated_orders'))}
<p class="note">batch_tag is the batch that last wrote each row. Latest ETL loads:</p>
{_table(batches) if len(batches) else '<p class="note">(no etl_batches rows)</p>'}
<p class="note">These are associations in labelled historical data, not proof of cause. Rates describe orders, not customers.</p>
</body></html>"""
    path.write_text(page, encoding="utf-8")
    return path


def compare_with_previous(out_dir: Path, scope: dict, fraud_rate_pct: float) -> dict:
    """Compare this run with the previous one (kept in run_history.json) and append this run.

    This is the evidence that re-running picks up newly loaded data: the report and the log say how many
    labelled orders and which batches are new since the last run.
    """
    import json
    path = out_dir / HISTORY_FILE
    try:
        history = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        history = []
    now = {"run_at": datetime.now().isoformat(timespec="seconds"), "labelled_orders": scope["labelled_orders"],
           "batches": scope["batches"], "fraud_rate_pct": round(fraud_rate_pct, 3)}
    prev = history[-1] if history else None
    if prev is None:
        diff = {"first_run": True, "text": "First run: no earlier run to compare with."}
    else:
        added = now["labelled_orders"] - prev["labelled_orders"]
        new_batches = [b for b in now["batches"] if b not in prev["batches"]]
        diff = {"first_run": False, "added_orders": added, "new_batches": new_batches, "previous_run": prev["run_at"],
                "text": (f"Since the previous run ({prev['run_at']}): {added:+,} labelled orders, "
                         f"{('new batches ' + ', '.join(new_batches)) if new_batches else 'no new batches'}, "
                         f"fraud rate {prev['fraud_rate_pct']:.2f}% -> {now['fraud_rate_pct']:.2f}%.")}
    try:
        path.write_text(json.dumps((history + [now])[-20:], indent=1), encoding="utf-8")
    except OSError as exc:
        log.warning("Could not save %s (%s) - run comparison will not be available next time", path, exc)
    return diff


def open_in_browser(path: str | Path) -> bool:
    """Open the report in the default web browser. Returns False (and says why) if that is not possible."""
    uri = Path(path).resolve().as_uri()
    try:
        ok = bool(webbrowser.open(uri, new=2))
    except Exception as exc:  # noqa: BLE001 - a missing browser must never fail the analysis
        log.warning("Could not open a browser (%s). Open this file manually: %s", exc, uri)
        return False
    if not ok:
        log.warning("No web browser could be opened automatically. Open this file manually: %s", uri)
    return ok


# ---------------------------------------------------------------------------------------------
# Entry point (CLI, Prefect flow, or ETL step)
# ---------------------------------------------------------------------------------------------
def run_jayden_analytics(output_dir: str | Path = REPORT_DIR, engine: Any = None, open_browser: bool = False,
                         batch_tag: str | None = None) -> dict[str, Any]:
    """Run the three queries over the ENTIRE dataset, draw the charts, write the HTML report.

    batch_tag exists only so generic callers can pass one: it is ignored, because the analysis must always
    cover history + all batches. open_browser=False by default so the ETL never pops windows up.
    """
    t0 = time.time()
    if batch_tag:
        log.warning("batch_tag=%r ignored: Jayden's analytics always cover the entire dataset", batch_tag)
    eng = engine or _default_engine()
    out_dir = Path(output_dir)

    _TIMINGS.clear()
    batches = fetch_etl_batches(eng)
    q1_tiers, q1_vs = query_1_spend_profile(eng)
    coverage, q2 = query_money_flow_and_coverage(eng)
    log.info("Scope: %s labelled orders across batches %s", f"{int(coverage['labelled_orders'].sum()):,}",
             coverage["batch_tag"].astype(str).tolist())
    q3 = query_3_same_day_velocity(eng)
    scope = check_full_scope(coverage, q1_tiers, q2, q3)

    findings = build_findings(q1_tiers, q1_vs, q2, q3)
    for key, title in (("q1", "Q1 Customer spend profile"), ("q2", "Q2 Where the money goes"), ("q3", "Q3 Same-day velocity")):
        log.info("%s", title)
        for line in findings[key]:
            log.info("  - %s", line)

    t1 = time.time()
    charts = generate_charts(q1_tiers, q1_vs, q2, q3, out_dir)
    _TIMINGS["Charts"] = round(time.time() - t1, 1)
    tables = {"coverage": coverage, "q1_tiers": q1_tiers, "q1_vs": q1_vs, "q2": q2, "q3": q3}
    fraud_rate = 100.0 * float(coverage["fraud_orders"].sum()) / scope["labelled_orders"]
    scope["since_previous"] = compare_with_previous(out_dir, scope, fraud_rate)
    log.info("%s", scope["since_previous"]["text"])
    scope["timings"] = dict(_TIMINGS)
    scope["seconds_so_far"] = round(time.time() - t0, 1)
    report = write_report(out_dir / REPORT_NAME, charts, tables, findings, scope, batches)
    log.info("Report written to %s. Run time %.1fs (%s)", report.resolve(), time.time() - t0,
             ", ".join(f"{k} {v}s" for k, v in _TIMINGS.items()))
    if open_browser:
        open_in_browser(report)
    return {"report_path": str(report.resolve()), "findings": [x for k in ("q1", "q2", "q3") for x in findings[k]],
            "findings_by_question": findings, "tables": tables, "charts": {k: str(v) for k, v in charts.items()},
            "scope": scope, "timings": dict(_TIMINGS), "seconds": round(time.time() - t0, 1)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description="Jayden's Trust & Safety analytics on the whole RDS dataset (PBI-23).")
    p.add_argument("--output-dir", default=str(REPORT_DIR), help="folder for the charts and the HTML report")
    p.add_argument("--no-open", action="store_true", help="do not open the report in the web browser")
    a = p.parse_args()
    try:
        res = run_jayden_analytics(output_dir=a.output_dir, open_browser=not a.no_open)
    except AnalyticsError as exc:
        log.error("%s", exc)
        raise SystemExit(1) from exc
    print("\n=== KEY FINDINGS ===")
    for line in res["findings"]:
        print("-", line)
    print(f"\nReport: {res['report_path']}  ({res['seconds']}s)")


if __name__ == "__main__":
    main()
