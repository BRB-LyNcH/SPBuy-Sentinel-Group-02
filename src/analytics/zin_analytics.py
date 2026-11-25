"""
PBI-23 - Zin's business analytics for SP-buy Trust & Safety analysts.

Loads the LATEST data from the team's RDS database (all ETL batches so far) and answers
three questions that change what an analyst does with their limited review time:

  Q1  Order size risk        Which order values / basket sizes carry the most fraud,
                             in rate and in money lost? -> which big orders to always review
  Q2  Timing & workload      Does fraud depend on the weekday or month, and how many fraud
                             orders per day does each country produce? -> when / where to staff
  Q3  Past behaviour signals Do a customer's last-50-day history (activity, cancellations,
                             refunds) predict fraud? -> simple watch-list rules

Data access
-----------
RDS (default): one SQL query joins labels + orders + customers on the team's keys
(src.analytics.pull_rds_analytics.run_sql_query, which uses src.db.load_rds.get_engine and
the DB_* settings in .env). The analysis itself is pandas + matplotlib/seaborn.
CSV (offline fallback for development): the same joined table built from data/raw with the
team's cleaning code, so the analysis can be tested when the AWS lab is off.

Run from the repo root:
    python -m src.analytics.zin_analytics                  # latest data from RDS
    python -m src.analytics.zin_analytics --source csv     # offline: data/raw/*_base.csv
Output: reports/zin/zin_fraud_insights.html + q1/q2/q3 PNG charts (opened by analysts).
The Prefect flow that runs this automatically is src/analytics/zin_flow.py (PBI-24).
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # render charts to files (no window), also inside Prefect
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

log = logging.getLogger(__name__)

REPORT_DIR = Path("reports/zin")

# Columns the 3 analyses need (keeps the RDS download small and fast)
ANALYTICS_SQL = """
SELECT
    l.country_code, l.order_id, l.customer_id, l.is_fraud, l.batch_tag,
    o.order_value, o.num_items_ordered, o.order_date,
    c.num_orders_last_50days, c.num_cancelled_orders_last_50days,
    c.num_refund_orders_last_50days, c.total_payment_last_50days
FROM labels l
JOIN orders o
  ON o.country_code = l.country_code AND o.order_id = l.order_id
LEFT JOIN customers c
  ON c.customer_id = l.customer_id
"""

# Bands chosen from the base-data distribution (median order $5.5, 99th percentile ~$31;
# median 2 items, 99th percentile 22 items) so each band is large enough to trust.
VALUE_BINS = [0, 2, 5, 10, 20, 50, np.inf]
VALUE_LABELS = ["<$2", "$2-5", "$5-10", "$10-20", "$20-50", "$50+"]
ITEM_BINS = [0, 1, 3, 6, 10, np.inf]
ITEM_LABELS = ["1", "2-3", "4-6", "7-10", "11+"]
RATE_BINS = [-0.001, 0, 0.1, 0.3, 1.0]
RATE_LABELS = ["0%", "0-10%", "10-30%", ">30%"]
ACTIVITY_BINS = [-1, 0, 1, 5, 20, 50, np.inf]
ACTIVITY_LABELS = ["0", "1", "2-5", "6-20", "21-50", "50+"]


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def load_orders(source: str = "rds", data_dir: str = "data/raw") -> pd.DataFrame:
    """One row per labelled order with the order + customer columns the analyses need."""
    if source == "rds":
        from src.analytics.pull_rds_analytics import run_sql_query
        df = run_sql_query(ANALYTICS_SQL)
    elif source == "csv":
        from src.cleaning import clean_all, load_raw
        customers, orders, labels = clean_all(*load_raw(data_dir))
        df = (labels.merge(orders, on=["country_code", "order_id"])
                    .merge(customers.drop(columns="country_code"), on="customer_id", how="left"))
        df["batch_tag"] = "base"
    else:
        raise ValueError("source must be 'rds' or 'csv'")

    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    for col in ["order_value", "num_items_ordered", "num_orders_last_50days",
                "num_cancelled_orders_last_50days", "num_refund_orders_last_50days",
                "total_payment_last_50days"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["is_fraud"] = df["is_fraud"].astype(int)
    df.attrs["source"] = "RDS" if source == "rds" else f"local CSV files ({data_dir}, offline test)"
    log.info("Loaded %d labelled orders from %s (fraud rate %.2f%%, batches: %s)",
             len(df), source, 100 * df["is_fraud"].mean(), sorted(df["batch_tag"].dropna().unique()))
    return df


def _summary(df: pd.DataFrame, by, base_rate: float) -> pd.DataFrame:
    """Orders, fraud orders, fraud rate, lift vs overall, and fraud value per group."""
    g = df.assign(fraud_value=df["order_value"].where(df["is_fraud"] == 1, 0.0)).groupby(by, observed=True)
    out = g.agg(orders=("is_fraud", "size"), fraud_orders=("is_fraud", "sum"), fraud_value=("fraud_value", "sum"))
    out["fraud_rate_%"] = 100 * out["fraud_orders"] / out["orders"]
    out["lift"] = (out["fraud_rate_%"] / 100) / base_rate          # 2.0 = twice as risky as average
    out["share_of_orders_%"] = 100 * out["orders"] / out["orders"].sum()
    out["share_of_fraud_value_%"] = 100 * out["fraud_value"] / out["fraud_value"].sum()
    return out.round(2)


# ---------------------------------------------------------------------------
# Q1 Order size risk
# ---------------------------------------------------------------------------
def q1_order_size(df: pd.DataFrame) -> dict:
    """Fraud rate and fraud money by order value band, by basket size, and both together."""
    base = df["is_fraud"].mean()
    d = df.assign(value_band=pd.cut(df["order_value"], VALUE_BINS, labels=VALUE_LABELS, right=False),
                  items_band=pd.cut(df["num_items_ordered"], ITEM_BINS, labels=ITEM_LABELS))
    by_value = _summary(d, "value_band", base)
    by_items = _summary(d, "items_band", base)
    heat = d.pivot_table(index="items_band", columns="value_band", values="is_fraud",
                         aggfunc="mean", observed=True) * 100

    big = d["order_value"] >= 20
    big_share_orders = 100 * big.mean()
    big_share_value = 100 * d.loc[big & (d["is_fraud"] == 1), "order_value"].sum() / \
        d.loc[d["is_fraud"] == 1, "order_value"].sum()
    top = by_value.loc["$50+"]
    days = max(d["order_date"].dt.normalize().nunique(), 1)
    insights = [
        f"Orders of $20 or more are only {big_share_orders:.1f}% of orders but {big_share_value:.0f}% "
        f"of the money lost to fraud.",
        f"$50+ orders are {top['fraud_rate_%']:.0f}% fraud ({top['lift']:.1f}x the average). Reviewing all "
        f"of them is about {top['orders'] / days:.0f} orders a day and covers {top['share_of_fraud_value_%']:.0f}% "
        f"of fraud value.",
        f"Baskets of 11+ items are {by_items.loc['11+', 'fraud_rate_%']:.0f}% fraud vs "
        f"{by_items.loc['1', 'fraud_rate_%']:.0f}% for single items; tiny orders (<$2) are also above "
        f"average ({by_value.loc['<$2', 'fraud_rate_%']:.0f}%), likely card-testing.",
    ]
    return {"by_value": by_value, "by_items": by_items, "heatmap": heat.round(1), "insights": insights}


# ---------------------------------------------------------------------------
# Q2 Timing & workload
# ---------------------------------------------------------------------------
def q2_timing_workload(df: pd.DataFrame) -> dict:
    """Fraud by weekday, monthly fraud-rate trend per country, and daily fraud workload per country."""
    base = df["is_fraud"].mean()
    d = df.dropna(subset=["order_date"]).copy()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    d["weekday"] = pd.Categorical(d["order_date"].dt.day_name(), weekday_order, ordered=True)
    d["month"] = d["order_date"].dt.to_period("M").astype(str)

    by_weekday = _summary(d, "weekday", base)
    monthly = (d.groupby(["month", "country_code"]).agg(orders=("is_fraud", "size"), fraud_rate=("is_fraud", "mean"))
                 .reset_index())
    monthly["fraud_rate_%"] = (100 * monthly["fraud_rate"]).round(2)
    monthly = monthly.drop(columns="fraud_rate")
    trend = monthly.pivot(index="month", columns="country_code", values="fraud_rate_%")

    days = max(d["order_date"].dt.normalize().nunique(), 1)
    workload = d.groupby("country_code").agg(orders=("is_fraud", "size"), fraud_orders=("is_fraud", "sum"))
    workload["orders_per_day"] = workload["orders"] / days
    workload["fraud_per_day"] = workload["fraud_orders"] / days
    workload["fraud_rate_%"] = 100 * workload["fraud_orders"] / workload["orders"]
    workload["share_of_fraud_%"] = 100 * workload["fraud_orders"] / workload["fraud_orders"].sum()
    workload = workload.sort_values("fraud_per_day", ascending=False).round(1)

    spread = by_weekday["fraud_rate_%"].max() - by_weekday["fraud_rate_%"].min()
    first, last = trend.index[0], trend.index[-1]
    change = (trend.loc[last] - trend.loc[first]).sort_values(ascending=False)
    busiest = workload.index[0]
    insights = [
        f"Weekday barely matters: fraud rate only varies by {spread:.1f} percentage points across the week, "
        f"so reviewer shifts can be planned on volume, not on the day.",
        f"Fraud is rising over time in {change.index[0]} ({trend.loc[first, change.index[0]]:.0f}% -> "
        f"{trend.loc[last, change.index[0]]:.0f}% from {first} to {last}) and {change.index[1]} "
        f"({trend.loc[first, change.index[1]]:.0f}% -> {trend.loc[last, change.index[1]]:.0f}%).",
        f"{busiest} produces the most fraud work: about {workload.loc[busiest, 'fraud_per_day']:.0f} fraud orders a "
        f"day ({workload.loc[busiest, 'share_of_fraud_%']:.0f}% of all fraud), so it needs the largest share of "
        f"analyst time.",
    ]
    return {"by_weekday": by_weekday, "monthly": monthly, "trend": trend, "workload": workload,
            "insights": insights}


# ---------------------------------------------------------------------------
# Q3 Past behaviour signals
# ---------------------------------------------------------------------------
def q3_past_behaviour(df: pd.DataFrame) -> dict:
    """How the customer's last-50-day activity, cancel rate and refund rate relate to fraud."""
    base = df["is_fraud"].mean()
    n = df["num_orders_last_50days"]
    d = df.assign(
        activity_band=pd.cut(n, ACTIVITY_BINS, labels=ACTIVITY_LABELS),
        cancel_band=pd.cut(df["num_cancelled_orders_last_50days"] / n.where(n > 0), RATE_BINS, labels=RATE_LABELS),
        refund_band=pd.cut(df["num_refund_orders_last_50days"] / n.where(n > 0), RATE_BINS, labels=RATE_LABELS),
    )
    by_activity = _summary(d, "activity_band", base)
    by_cancel = _summary(d, "cancel_band", base)
    by_refund = _summary(d, "refund_band", base)

    # A simple watch-list rule an analyst can apply without a model
    rule = (n <= 1) | (d["cancel_band"] == ">30%") | (d["refund_band"] == ">30%")
    rule_summary = pd.DataFrame({
        "orders": [int(rule.sum()), int((~rule).sum())],
        "fraud_rate_%": [100 * d.loc[rule, "is_fraud"].mean(), 100 * d.loc[~rule, "is_fraud"].mean()],
        "share_of_fraud_%": [100 * d.loc[rule, "is_fraud"].sum() / d["is_fraud"].sum(),
                             100 * d.loc[~rule, "is_fraud"].sum() / d["is_fraud"].sum()],
    }, index=["on watch-list", "not on watch-list"]).round(1)

    insights = [
        f"Customers with 0-1 orders in the last 50 days are the riskiest: "
        f"{by_activity.loc['0', 'fraud_rate_%']:.0f}% / {by_activity.loc['1', 'fraud_rate_%']:.0f}% fraud, "
        f"vs {by_activity.loc['50+', 'fraud_rate_%']:.0f}% for very active customers.",
        f"A cancel rate above 30% ({by_cancel.loc['>30%', 'lift']:.1f}x) or a refund rate above 30% "
        f"({by_refund.loc['>30%', 'lift']:.1f}x) roughly triples the risk, while customers with a few refunds "
        f"(0-10%) are safer than average ({by_refund.loc['0-10%', 'fraud_rate_%']:.0f}%).",
        f"Watch-list rule (0-1 recent orders OR >30% cancel OR >30% refund): "
        f"{rule_summary.loc['on watch-list', 'orders']:,} orders at "
        f"{rule_summary.loc['on watch-list', 'fraud_rate_%']:.0f}% fraud, catching "
        f"{rule_summary.loc['on watch-list', 'share_of_fraud_%']:.0f}% of all fraud.",
    ]
    return {"by_activity": by_activity, "by_cancel": by_cancel, "by_refund": by_refund,
            "watch_list": rule_summary, "insights": insights}


# ---------------------------------------------------------------------------
# Charts + report
# ---------------------------------------------------------------------------
def make_charts(q1: dict, q2: dict, q3: dict, base_rate: float, out_dir: Path = REPORT_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    avg = 100 * base_rate
    paths = []

    # Q1: fraud rate by value band (bars) + share of fraud money (line), and value x items heatmap
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    bv = q1["by_value"].reset_index()
    sns.barplot(data=bv, x="value_band", y="fraud_rate_%", color="#4C72B0", ax=axes[0])
    axes[0].axhline(avg, ls="--", c="grey", label=f"average {avg:.1f}%")
    ax2 = axes[0].twinx()
    ax2.plot(range(len(bv)), bv["share_of_fraud_value_%"], "o-", c="#C44E52", label="share of fraud $")
    ax2.set_ylabel("share of fraud value (%)"); ax2.grid(False)
    axes[0].set(title="Q1a Fraud rate and share of fraud money by order value", xlabel="order value", ylabel="fraud rate (%)")
    axes[0].legend(loc="upper left"); ax2.legend(loc="upper center")
    sns.heatmap(q1["heatmap"], annot=True, fmt=".0f", cmap="Reds", ax=axes[1], cbar_kws={"label": "fraud rate (%)"})
    axes[1].set(title="Q1b Fraud rate (%) by basket size x order value", xlabel="order value", ylabel="items in order")
    fig.tight_layout(); p = out_dir / "q1_order_size_risk.png"; fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    # Q2: weekday (flat) + monthly trend per country + fraud orders per day per country
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.barplot(data=q2["by_weekday"].reset_index(), x="weekday", y="fraud_rate_%", color="#4C72B0", ax=axes[0])
    axes[0].axhline(avg, ls="--", c="grey")
    axes[0].set(title="Q2a Fraud rate by weekday (flat)", xlabel="", ylabel="fraud rate (%)")
    axes[0].tick_params(axis="x", rotation=30)
    q2["trend"].plot(marker="o", ax=axes[1])
    axes[1].set(title="Q2b Monthly fraud rate by country", xlabel="month", ylabel="fraud rate (%)")
    axes[1].legend(title="country")
    wl = q2["workload"].reset_index()
    sns.barplot(data=wl, x="country_code", y="fraud_per_day", color="#C44E52", ax=axes[2])
    axes[2].set(title="Q2c Fraud orders per day (analyst workload)", xlabel="country", ylabel="fraud orders / day")
    fig.tight_layout(); p = out_dir / "q2_timing_workload.png"; fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    # Q3: lift by activity, cancel rate, refund rate
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for ax, key, title in [(axes[0], "by_activity", "orders in last 50 days"),
                           (axes[1], "by_cancel", "cancel rate (last 50 days)"),
                           (axes[2], "by_refund", "refund rate (last 50 days)")]:
        t = q3[key].reset_index()
        colors = ["#C44E52" if v > 1.5 else "#4C72B0" for v in t["lift"]]
        ax.bar(t.iloc[:, 0].astype(str), t["lift"], color=colors)
        ax.axhline(1, ls="--", c="grey")
        ax.set(title=f"Q3 Fraud lift by {title}", xlabel=title, ylabel="lift vs average (1 = average)")
    fig.tight_layout(); p = out_dir / "q3_past_behaviour.png"; fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)
    return paths


def write_report(df: pd.DataFrame, q1: dict, q2: dict, q3: dict, out_dir: Path = REPORT_DIR) -> Path:
    """One HTML page for Trust & Safety analysts: key findings first, then tables and charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t = lambda frame: frame.to_html(border=0, classes="tbl")
    li = lambda items: "".join(f"<li>{x}</li>" for x in items)
    batches = ", ".join(sorted(df["batch_tag"].dropna().astype(str).unique()))
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Zin - Fraud insights</title>
<style>body{{font-family:Arial,sans-serif;margin:24px;max-width:1200px;color:#222}}
h1,h2{{color:#1b365d}} .tbl{{border-collapse:collapse;font-size:13px;margin:8px 0 18px}}
.tbl td,.tbl th{{border:1px solid #ccc;padding:4px 8px;text-align:right}} .tbl th{{background:#f0f4f8}}
img{{max-width:100%;border:1px solid #ddd;margin:8px 0 24px}} .meta{{color:#666}}</style></head><body>
<h1>SP-buy fraud insights for Trust &amp; Safety (Zin)</h1>
<p class="meta">Generated {datetime.now():%Y-%m-%d %H:%M} from {df.attrs.get("source", "RDS")}: {len(df):,} labelled orders,
batches [{batches}], overall fraud rate {100 * df['is_fraud'].mean():.2f}%.</p>
<h2>Q1 Order size risk</h2><ul>{li(q1['insights'])}</ul>
<img src="q1_order_size_risk.png">{t(q1['by_value'])}{t(q1['by_items'])}
<h2>Q2 Timing &amp; workload</h2><ul>{li(q2['insights'])}</ul>
<img src="q2_timing_workload.png">{t(q2['workload'])}{t(q2['trend'])}
<h2>Q3 Past behaviour signals</h2><ul>{li(q3['insights'])}</ul>
<img src="q3_past_behaviour.png">{t(q3['watch_list'])}{t(q3['by_activity'])}{t(q3['by_cancel'])}{t(q3['by_refund'])}
</body></html>"""
    path = out_dir / "zin_fraud_insights.html"
    path.write_text(html, encoding="utf-8")
    return path


def run_all(source: str = "rds", out_dir: str | Path = REPORT_DIR) -> dict:
    """Load -> 3 analyses -> charts -> HTML report. Used by the CLI and by the Prefect flow."""
    out_dir = Path(out_dir)
    df = load_orders(source)
    q1, q2, q3 = q1_order_size(df), q2_timing_workload(df), q3_past_behaviour(df)
    charts = make_charts(q1, q2, q3, df["is_fraud"].mean(), out_dir)
    report = write_report(df, q1, q2, q3, out_dir)
    return {"rows": len(df), "q1": q1, "q2": q2, "q3": q3, "charts": charts, "report": report}


def main() -> None:
    parser = argparse.ArgumentParser(description="Zin's PBI-23 fraud insights for Trust & Safety analysts.")
    parser.add_argument("--source", choices=["rds", "csv"], default="rds", help="rds (default) or csv (offline)")
    parser.add_argument("--out-dir", default=str(REPORT_DIR))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    res = run_all(args.source, args.out_dir)
    for name in ("q1", "q2", "q3"):
        print(f"\n=== {name.upper()} ===")
        for line in res[name]["insights"]:
            print(" -", line)
    print(f"\nReport: {res['report']}")


if __name__ == "__main__":
    main()
