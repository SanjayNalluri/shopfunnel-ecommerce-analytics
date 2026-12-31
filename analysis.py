"""ShopFunnel | analysis.py
Reads data/sessions.csv and writes every result the dashboard needs into outputs/.

Modules
  1. Funnel and revenue leakage
  2. Segment analysis with statistical tests
  3. Weekly cohort retention
  4. RFM customer segmentation
  5. Purchase prediction (Logistic Regression vs XGBoost, SHAP)
  6. Inputs for the what-if simulator and the A/B test planner

Usage (from the ShopFunnel folder):
    python analysis.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint, proportions_ztest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
import shap

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

STEPS = [
    ("Sessions", None),
    ("Viewed item", "viewed_item"),
    ("Added to cart", "added_to_cart"),
    ("Began checkout", "began_checkout"),
    ("Added payment", "added_payment"),
    ("Purchased", "purchased"),
]
RANDOM_STATE = 42
# GA4 sample placeholders that are not real segments; never used as a benchmark
NOT_REAL = {"(data deleted)", "<Other>", "(not set)", "(unknown)"}


def load():
    df = pd.read_csv(ROOT / "data" / "sessions.csv", parse_dates=["session_date"])
    for col in ["device", "country", "medium"]:
        df[col] = df[col].fillna("(unknown)").astype(str)
    df["medium"] = df["medium"].replace({"(none)": "direct"})
    df["is_returning"] = (df["session_number"] > 1).astype(int)
    df["user_type"] = np.where(df["is_returning"] == 1, "Returning", "New")
    return df


def step_counts(d):
    counts = [len(d)]
    for _, col in STEPS[1:]:
        counts.append(int(d[col].sum()))
    return counts


# ---------------------------------------------------------------- 1. Funnel
def funnel(df):
    counts = step_counts(df)
    revenue = df["revenue"].sum()
    aov = revenue / max(df["transactions"].sum(), 1)
    rev_per_purchase_session = revenue / max(counts[-1], 1)
    rows = []
    for i, (name, _) in enumerate(STEPS):
        prev = counts[i - 1] if i > 0 else counts[0]
        lost = prev - counts[i] if i > 0 else 0
        rows.append({
            "step": name,
            "sessions": counts[i],
            "pct_of_sessions": counts[i] / counts[0] * 100,
            "step_conversion": counts[i] / prev * 100 if prev else 0,
            "lost_from_previous": lost,
            "drop_off_pct": lost / prev * 100 if prev and i > 0 else 0,
        })
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "funnel.csv", index=False)

    daily = df.groupby("session_date").agg(
        sessions=("session_id", "size"), purchases=("purchased", "sum"), revenue=("revenue", "sum")
    ).reset_index()
    daily["conversion_rate"] = daily["purchases"] / daily["sessions"] * 100
    daily.to_csv(OUT / "daily.csv", index=False)

    summary = {
        "sessions": int(counts[0]),
        "users": int(df["user_pseudo_id"].nunique()),
        "purchase_sessions": int(counts[-1]),
        "transactions": int(df["transactions"].sum()),
        "revenue_usd": float(revenue),
        "aov_usd": float(aov),
        "revenue_per_purchase_session": float(rev_per_purchase_session),
        "conversion_rate_pct": counts[-1] / counts[0] * 100,
        "date_from": str(df["session_date"].min().date()),
        "date_to": str(df["session_date"].max().date()),
        "days": int(df["session_date"].nunique()),
        "biggest_dropoff_step": f.loc[f["drop_off_pct"].idxmax(), "step"],
        "biggest_dropoff_pct": float(f["drop_off_pct"].max()),
    }
    return f, summary


# -------------------------------------------------------------- 2. Segments
def segment_table(df, col, min_share=0.01):
    total = len(df)
    g = df.groupby(col).agg(
        sessions=("session_id", "size"),
        purchases=("purchased", "sum"),
        revenue=("revenue", "sum"),
        transactions=("transactions", "sum"),
    )
    g = g[g["sessions"] >= total * min_share].copy()
    g["conversion_rate"] = g["purchases"] / g["sessions"] * 100
    lo, hi = proportion_confint(g["purchases"], g["sessions"], method="wilson")
    g["ci_low"], g["ci_high"] = lo * 100, hi * 100
    g["revenue_per_session"] = g["revenue"] / g["sessions"]
    g["aov"] = g["revenue"] / g["transactions"].replace(0, np.nan)

    # Each group against the rest of the traffic, Holm-corrected
    pvals, h = [], []
    for name in g.index:
        a = df[df[col] == name]["purchased"]
        b = df[df[col] != name]["purchased"]
        _, p = proportions_ztest([a.sum(), b.sum()], [len(a), len(b)])
        pvals.append(p)
        pa, pb = a.mean(), b.mean()
        h.append(2 * np.arcsin(np.sqrt(pa)) - 2 * np.arcsin(np.sqrt(pb)))  # Cohen's h
    g["p_value_vs_rest"] = pvals
    g["p_value_holm"] = multipletests(pvals, method="holm")[1]
    g["significant"] = g["p_value_holm"] < 0.05
    g["cohens_h"] = h

    chi2, p_chi, _, _ = stats.chi2_contingency(
        np.array([g["purchases"], g["sessions"] - g["purchases"]])
    )
    g = g.reset_index().rename(columns={col: "segment"}).sort_values("conversion_rate", ascending=False)
    return g, {"chi2": float(chi2), "p_value": float(p_chi)}


def segments(df):
    results = {}
    for col, label in [("device", "Device"), ("medium", "Channel"), ("user_type", "New vs returning"), ("country", "Country")]:
        t, test = segment_table(df, col, min_share=0.02 if col == "country" else 0.01)
        t.insert(0, "dimension", label)
        t.to_csv(OUT / f"segment_{col}.csv", index=False)
        results[label] = test

    # Step-level conversion for each device and channel (used to find benchmarks)
    rows = []
    for col in ["device", "medium"]:
        for name, d in df.groupby(col):
            if len(d) < len(df) * 0.02 or name in NOT_REAL:
                continue
            c = step_counts(d)
            for i in range(1, len(STEPS)):
                rows.append({"dimension": col, "segment": name, "step": STEPS[i][0],
                             "step_conversion": c[i] / c[i - 1] if c[i - 1] else 0,
                             "sessions_entering": c[i - 1]})
    pd.DataFrame(rows).to_csv(OUT / "segment_step_rates.csv", index=False)
    return results


# --------------------------------------------------------------- 3. Cohorts
def cohorts(df):
    d = df[["user_pseudo_id", "session_date", "purchased"]].copy()
    d["week"] = d["session_date"].dt.to_period("W-SUN").dt.start_time
    first = d.groupby("user_pseudo_id")["week"].min().rename("cohort")
    d = d.join(first, on="user_pseudo_id")
    d["week_offset"] = ((d["week"] - d["cohort"]).dt.days // 7).astype(int)
    active = d.groupby(["cohort", "week_offset"])["user_pseudo_id"].nunique().unstack(fill_value=0)
    size = active[0]
    retention = active.div(size, axis=0) * 100
    retention.insert(0, "cohort_users", size)
    retention.index = retention.index.strftime("%Y-%m-%d")
    retention.to_csv(OUT / "cohort_retention.csv")

    buyers = d[d["purchased"] == 1].groupby("user_pseudo_id")["session_date"].nunique()
    repeat_rate = float((buyers > 1).mean() * 100) if len(buyers) else 0.0
    week1 = retention[1].iloc[:-1].mean() if 1 in retention.columns else 0.0
    return {"avg_week1_retention_pct": float(week1), "repeat_purchase_rate_pct": repeat_rate,
            "buyers": int(len(buyers))}


# ------------------------------------------------------------------- 4. RFM
def rfm(df):
    p = df[df["purchased"] == 1]
    ref = df["session_date"].max() + pd.Timedelta(days=1)
    r = p.groupby("user_pseudo_id").agg(
        last_purchase=("session_date", "max"), frequency=("session_id", "nunique"), monetary=("revenue", "sum")
    )
    r["recency_days"] = (ref - r["last_purchase"]).dt.days
    r["R"] = pd.qcut(r["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    r["M"] = pd.qcut(r["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    r["F"] = np.select([r["frequency"] >= 3, r["frequency"] == 2], [5, 3], default=1)

    def label(row):
        if row.R >= 4 and row.F >= 3:
            return "Champions"
        if row.F >= 3:
            return "Loyal"
        if row.R >= 4 and row.M >= 4:
            return "Potential loyalists"
        if row.R >= 4:
            return "New buyers"
        if row.R <= 2 and (row.M >= 4 or row.F >= 3):
            return "At risk (high value)"
        if row.R <= 2:
            return "Hibernating"
        return "Need attention"

    r["segment"] = r.apply(label, axis=1)
    seg = r.groupby("segment").agg(
        customers=("frequency", "size"), revenue=("monetary", "sum"),
        avg_recency_days=("recency_days", "mean"), avg_orders=("frequency", "mean"), avg_spend=("monetary", "mean"),
    ).reset_index()
    seg["revenue_share_pct"] = seg["revenue"] / seg["revenue"].sum() * 100
    seg["customer_share_pct"] = seg["customers"] / seg["customers"].sum() * 100
    actions = {
        "Champions": "Reward and ask for reviews; early access to new products",
        "Loyal": "Loyalty points and bundles to raise order value",
        "Potential loyalists": "Recommend related products to drive a second order",
        "New buyers": "Welcome series and a second-order discount",
        "At risk (high value)": "Personal win-back offer before they are lost",
        "Hibernating": "Low-cost reactivation email; do not overspend",
        "Need attention": "Time-limited offer based on past categories",
    }
    seg["recommended_action"] = seg["segment"].map(actions)
    seg = seg.sort_values("revenue", ascending=False)
    seg.to_csv(OUT / "rfm_segments.csv", index=False)
    r.reset_index()[["user_pseudo_id", "recency_days", "frequency", "monetary", "R", "F", "M", "segment"]].to_csv(
        OUT / "rfm_customers.csv", index=False)
    top20 = r["monetary"].sort_values(ascending=False)
    share_top20 = top20.head(max(int(len(top20) * 0.2), 1)).sum() / max(top20.sum(), 1) * 100
    return {"rfm_customers": int(len(r)), "top20_customer_revenue_share_pct": float(share_top20)}


# ------------------------------------------------------------ 5. ML model
def model(df):
    d = df.copy()
    top_medium = d["medium"].value_counts().head(6).index
    top_country = d["country"].value_counts().head(10).index
    d["medium_g"] = np.where(d["medium"].isin(top_medium), d["medium"], "other")
    d["country_g"] = np.where(d["country"].isin(top_country), d["country"], "other")
    d["session_number_c"] = d["session_number"].clip(upper=10)
    d["day_of_week"] = d["session_date"].dt.day_of_week
    d["is_weekend"] = (d["day_of_week"] >= 5).astype(int)

    # Only signals available before checkout, so the model cannot "see" the purchase
    num = ["item_views", "viewed_item", "added_to_cart", "session_number_c", "is_returning", "is_weekend"]
    cat = ["device", "medium_g", "country_g"]
    y = d["purchased"].astype(int)

    # Time-based split: train on earlier sessions, test on the last ~25% of days
    cutoff = d["session_date"].sort_values().iloc[int(len(d) * 0.75)]
    train, test = d["session_date"] < cutoff, d["session_date"] >= cutoff

    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cat),
    ])
    logit = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    logit.fit(d.loc[train, num + cat], y[train])
    p_logit = logit.predict_proba(d.loc[test, num + cat])[:, 1]

    X = pd.get_dummies(d[num + cat], columns=cat, dtype=float)
    X.columns = [c.replace("[", "(").replace("]", ")").replace("<", "lt") for c in X.columns]
    pos = max(y[train].sum(), 1)
    xgb = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, scale_pos_weight=(len(y[train]) - pos) / pos,
                        eval_metric="aucpr", random_state=RANDOM_STATE, n_jobs=2)
    xgb.fit(X[train], y[train])
    p_xgb = xgb.predict_proba(X[test])[:, 1]

    yt = y[test].values
    base_rate = yt.mean()

    def capture(p, top=0.10):
        k = max(int(len(p) * top), 1)
        idx = np.argsort(-p)[:k]
        return yt[idx].sum() / max(yt.sum(), 1) * 100

    metrics = {
        "train_until": str(cutoff.date()),
        "test_sessions": int(test.sum()),
        "test_purchase_rate_pct": float(base_rate * 100),
        "logit_roc_auc": float(roc_auc_score(yt, p_logit)),
        "logit_pr_auc": float(average_precision_score(yt, p_logit)),
        "xgb_roc_auc": float(roc_auc_score(yt, p_xgb)),
        "xgb_pr_auc": float(average_precision_score(yt, p_xgb)),
        "xgb_top10_capture_pct": float(capture(p_xgb)),
        "logit_top10_capture_pct": float(capture(p_logit)),
    }

    curves = []
    for name, p in [("Logistic Regression", p_logit), ("XGBoost", p_xgb)]:
        fpr, tpr, _ = roc_curve(yt, p)
        step = max(len(fpr) // 300, 1)
        curves += [{"model": name, "curve": "ROC", "x": a, "y": b} for a, b in zip(fpr[::step], tpr[::step])]
        prec, rec, _ = precision_recall_curve(yt, p)
        step = max(len(prec) // 300, 1)
        curves += [{"model": name, "curve": "PR", "x": a, "y": b} for a, b in zip(rec[::step], prec[::step])]
    pd.DataFrame(curves).to_csv(OUT / "model_curves.csv", index=False)

    # Gains table: share of purchases captured by each decile of predicted probability
    order = np.argsort(-p_xgb)
    deciles = np.array_split(yt[order], 10)
    gains = pd.DataFrame({
        "decile": range(1, 11),
        "purchase_rate_pct": [x.mean() * 100 for x in deciles],
        "cumulative_capture_pct": np.cumsum([x.sum() for x in deciles]) / max(yt.sum(), 1) * 100,
    })
    gains.to_csv(OUT / "model_gains.csv", index=False)

    sample = X[test].sample(min(5000, int(test.sum())), random_state=RANDOM_STATE)
    sv = shap.TreeExplainer(xgb).shap_values(sample)
    imp = pd.DataFrame({"feature": sample.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)})
    imp = imp.sort_values("mean_abs_shap", ascending=False).head(15)
    imp.to_csv(OUT / "shap_importance.csv", index=False)
    metrics["top_feature"] = imp.iloc[0]["feature"]
    return metrics


# --------------------------------------------- 6. Simulator / A/B inputs
def simulator_inputs(funnel_df, summary):
    rates = pd.read_csv(OUT / "segment_step_rates.csv")
    rows = []
    base_rev = summary["revenue_usd"]
    for i in range(1, len(STEPS)):
        step = STEPS[i][0]
        cur = funnel_df.loc[i, "step_conversion"] / 100
        r = rates[(rates["step"] == step)]
        best = r.loc[r["step_conversion"].idxmax()] if len(r) else None
        bench = float(best["step_conversion"]) if best is not None else cur
        bench = max(bench, cur)
        gain = base_rev * (bench / cur - 1) if cur else 0
        rows.append({
            "step": step,
            "current_rate_pct": cur * 100,
            "benchmark_rate_pct": bench * 100,
            "benchmark_segment": f"{best['segment']} ({best['dimension']})" if best is not None else "-",
            "revenue_gain_if_benchmark_usd": gain,
            "sessions_entering_per_day": funnel_df.loc[i - 1, "sessions"] / summary["days"],
        })
    opp = pd.DataFrame(rows).sort_values("revenue_gain_if_benchmark_usd", ascending=False)
    opp["priority"] = range(1, len(opp) + 1)
    opp.to_csv(OUT / "opportunities.csv", index=False)
    return opp.iloc[0].to_dict()


def main():
    df = load()
    print(f"Loaded {len(df):,} sessions")
    f, summary = funnel(df)
    print("1. Funnel done")
    summary["segment_tests"] = segments(df)
    print("2. Segments done")
    summary.update(cohorts(df))
    print("3. Cohorts done")
    summary.update(rfm(df))
    print("4. RFM done")
    summary["model"] = model(df)
    print("5. Model done")
    top = simulator_inputs(f, summary)
    summary["top_opportunity"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in top.items()}
    print("6. Opportunities done")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    m = summary["model"]
    print("\n===== KEY RESULTS =====")
    print(f"Sessions {summary['sessions']:,} | users {summary['users']:,} | {summary['date_from']} to {summary['date_to']}")
    print(f"Conversion {summary['conversion_rate_pct']:.2f}% | revenue ${summary['revenue_usd']:,.0f} | AOV ${summary['aov_usd']:.2f}")
    print(f"Biggest drop-off: {summary['biggest_dropoff_step']} ({summary['biggest_dropoff_pct']:.1f}% of sessions lost at this step)")
    print(f"Week-1 retention {summary['avg_week1_retention_pct']:.1f}% | repeat purchase {summary['repeat_purchase_rate_pct']:.1f}%")
    print(f"Top 20% customers = {summary['top20_customer_revenue_share_pct']:.1f}% of revenue")
    print(f"XGBoost ROC-AUC {m['xgb_roc_auc']:.3f} PR-AUC {m['xgb_pr_auc']:.3f} (LogReg {m['logit_roc_auc']:.3f}/{m['logit_pr_auc']:.3f})")
    print(f"Top 10% scored sessions capture {m['xgb_top10_capture_pct']:.1f}% of purchases | top driver: {m['top_feature']}")
    t = summary["top_opportunity"]
    print(f"Fix first: {t['step']} ({t['current_rate_pct']:.1f}% -> {t['benchmark_rate_pct']:.1f}%), +${t['revenue_gain_if_benchmark_usd']:,.0f}")


if __name__ == "__main__":
    main()
