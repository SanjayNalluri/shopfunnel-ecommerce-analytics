"""ShopFunnel | app.py
Interactive dashboard for the ShopFunnel analysis.

Run locally (from the ShopFunnel folder):
    streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

OUT = Path(__file__).parent / "outputs"
st.set_page_config(page_title="ShopFunnel", page_icon="🛒", layout="wide")


@st.cache_data
def load():
    data = {p.stem: pd.read_csv(p) for p in OUT.glob("*.csv")}
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    return data, summary


D, S = load()
M = S["model"]
money = lambda v: f"${v:,.0f}"

st.sidebar.title("🛒 ShopFunnel")
st.sidebar.caption("E-commerce conversion & revenue analytics on the Google Merchandise Store (GA4 sample data)")
page = st.sidebar.radio("Go to", [
    "Overview", "1. Funnel & revenue leakage", "2. Segments & significance", "3. Cohort retention",
    "4. RFM customer segments", "5. Purchase prediction", "6. What-if revenue simulator", "7. A/B test planner",
])
st.sidebar.markdown("---")
st.sidebar.caption(f"Data: {S['date_from']} to {S['date_to']} · {S['sessions']:,} sessions · {S['users']:,} users")

# ------------------------------------------------------------------ Overview
if page == "Overview":
    st.title("ShopFunnel: where is the store losing revenue, and what should it fix first?")
    st.write("Most visitors leave without buying. This dashboard finds **where** they drop off, **who** drops off, "
             "**which customers** matter most, **who** is likely to buy, and **which fix** is worth the most.")
    c = st.columns(5)
    c[0].metric("Sessions", f"{S['sessions']:,}")
    c[1].metric("Conversion rate", f"{S['conversion_rate_pct']:.2f}%")
    c[2].metric("Revenue", money(S["revenue_usd"]))
    c[3].metric("Average order value", f"${S['aov_usd']:.2f}")
    c[4].metric("Repeat purchase rate", f"{S['repeat_purchase_rate_pct']:.1f}%")

    t = S["top_opportunity"]
    st.subheader("Key findings")
    st.markdown(f"""
- **Fix first: {t['step']}.** Its conversion is **{t['current_rate_pct']:.1f}%**, while the best segment
  ({t['benchmark_segment']}) reaches **{t['benchmark_rate_pct']:.1f}%**. Closing that gap is worth about
  **{money(t['revenue_gain_if_benchmark_usd'])}** over the same period (estimate).
- **Customer concentration:** the top 20% of buyers bring **{S['top20_customer_revenue_share_pct']:.1f}%** of revenue.
- **Retention:** on average only **{S['avg_week1_retention_pct']:.1f}%** of new users come back the next week.
- **Prediction:** the XGBoost model scores sessions with ROC-AUC **{M['xgb_roc_auc']:.3f}**; the top 10% of scored
  sessions contain **{M['xgb_top10_capture_pct']:.1f}%** of all purchases.
""")
    daily = D["daily"]
    fig = px.line(daily, x="session_date", y=["sessions"], labels={"value": "Sessions", "session_date": ""})
    fig2 = px.line(daily, x="session_date", y="conversion_rate", labels={"conversion_rate": "Conversion %", "session_date": ""})
    a, b = st.columns(2)
    a.plotly_chart(fig.update_layout(title="Daily sessions", showlegend=False), width="stretch")
    b.plotly_chart(fig2.update_layout(title="Daily conversion rate (%)"), width="stretch")
    st.caption("Revenue figures marked 'estimate' are modelled, not observed sales.")

# -------------------------------------------------------------------- Funnel
elif page == "1. Funnel & revenue leakage":
    st.title("1. Purchase funnel and revenue leakage")
    f = D["funnel"]
    fig = go.Figure(go.Funnel(y=f["step"], x=f["sessions"], textinfo="value+percent initial"))
    st.plotly_chart(fig.update_layout(height=450), width="stretch")
    show = f.copy()
    show["pct_of_sessions"] = show["pct_of_sessions"].map("{:.2f}%".format)
    show["step_conversion"] = show["step_conversion"].map("{:.1f}%".format)
    show["drop_off_pct"] = show["drop_off_pct"].map("{:.1f}%".format)
    st.dataframe(show.rename(columns={
        "step": "Step", "sessions": "Sessions", "pct_of_sessions": "% of all sessions",
        "step_conversion": "Conversion from previous step", "lost_from_previous": "Sessions lost",
        "drop_off_pct": "Drop-off at this step"}), hide_index=True, width="stretch")
    leak = f.iloc[1:]
    fig = px.bar(leak, x="step", y="drop_off_pct", text=leak["drop_off_pct"].map("{:.1f}%".format),
                 title="Share of sessions lost at each step", labels={"drop_off_pct": "% lost", "step": ""})
    st.plotly_chart(fig, width="stretch")
    st.info(f"The biggest drop-off is at **{S['biggest_dropoff_step']}**: **{S['biggest_dropoff_pct']:.1f}%** of the "
            "sessions that reached the previous step stop here. Page 6 shows which step is worth the most to fix.")

# ------------------------------------------------------------------ Segments
elif page == "2. Segments & significance":
    st.title("2. Who converts? Segment comparison with statistical tests")
    options = {"Device": "segment_device", "Channel": "segment_medium", "New vs returning": "segment_user_type",
               "Country": "segment_country"}
    dim = st.selectbox("Compare by", list(options))
    t = D[options[dim]].copy()
    fig = go.Figure(go.Bar(
        x=t["segment"], y=t["conversion_rate"],
        error_y=dict(type="data", symmetric=False, array=t["ci_high"] - t["conversion_rate"],
                     arrayminus=t["conversion_rate"] - t["ci_low"]),
        marker_color=np.where(t["significant"], "#1f77b4", "#c7c7c7")))
    fig.update_layout(title=f"Conversion rate by {dim.lower()} (95% confidence intervals)", yaxis_title="Conversion %")
    st.plotly_chart(fig, width="stretch")
    test = S["segment_tests"][dim]
    st.write(f"**Chi-square test across all groups:** χ² = {test['chi2']:,.1f}, p = {test['p_value']:.2e} "
             f"→ {'conversion differs between groups' if test['p_value'] < 0.05 else 'no significant difference'}.")
    show = t[["segment", "sessions", "purchases", "conversion_rate", "revenue_per_session", "aov",
              "p_value_holm", "cohens_h", "significant"]].copy()
    show["conversion_rate"] = show["conversion_rate"].map("{:.2f}%".format)
    show["revenue_per_session"] = show["revenue_per_session"].map("${:.2f}".format)
    show["aov"] = show["aov"].map(lambda v: "-" if pd.isna(v) else f"${v:.2f}")
    show["p_value_holm"] = show["p_value_holm"].map("{:.2e}".format)
    show["cohens_h"] = show["cohens_h"].map("{:+.3f}".format)
    st.dataframe(show.rename(columns={
        "segment": "Segment", "sessions": "Sessions", "purchases": "Purchases", "conversion_rate": "Conversion",
        "revenue_per_session": "Revenue / session", "aov": "AOV", "p_value_holm": "p-value (Holm, vs rest)",
        "cohens_h": "Effect size (Cohen's h)", "significant": "Significant?"}), hide_index=True, width="stretch")
    st.caption("Grey bars are not significantly different from the rest of the traffic after Holm correction for multiple tests.")

# ------------------------------------------------------------------- Cohorts
elif page == "3. Cohort retention":
    st.title("3. Weekly cohort retention")
    c = D["cohort_retention"].set_index(D["cohort_retention"].columns[0])
    sizes = c.pop("cohort_users")
    weeks = [w for w in c.columns if int(w) <= 12]
    z = c[weeks].replace(0, np.nan)
    z.iloc[:, 0] = 100
    fig = px.imshow(z.values, x=[f"Week {w}" for w in weeks], y=[f"{i} ({n:,})" for i, n in zip(c.index, sizes)],
                    color_continuous_scale="Blues", aspect="auto", text_auto=".1f", zmax=25)
    fig.update_layout(height=650, title="% of each weekly cohort that returns (rows: first-visit week, users)")
    st.plotly_chart(fig, width="stretch")
    a, b = st.columns(2)
    a.metric("Average week-1 retention", f"{S['avg_week1_retention_pct']:.1f}%")
    b.metric("Buyers who purchased again", f"{S['repeat_purchase_rate_pct']:.1f}%")

# ----------------------------------------------------------------------- RFM
elif page == "4. RFM customer segments":
    st.title("4. RFM segmentation of buyers")
    s = D["rfm_segments"]
    a, b = st.columns(2)
    a.plotly_chart(px.bar(s, x="segment", y="customer_share_pct", title="Share of buyers (%)",
                          labels={"customer_share_pct": "%", "segment": ""}), width="stretch")
    b.plotly_chart(px.bar(s, x="segment", y="revenue_share_pct", title="Share of revenue (%)",
                          labels={"revenue_share_pct": "%", "segment": ""}), width="stretch")
    show = s[["segment", "customers", "revenue", "avg_recency_days", "avg_orders", "avg_spend", "recommended_action"]].copy()
    show["revenue"] = show["revenue"].map(money)
    show["avg_spend"] = show["avg_spend"].map("${:.2f}".format)
    show["avg_recency_days"] = show["avg_recency_days"].map("{:.0f}".format)
    show["avg_orders"] = show["avg_orders"].map("{:.2f}".format)
    st.dataframe(show.rename(columns={
        "segment": "Segment", "customers": "Buyers", "revenue": "Revenue", "avg_recency_days": "Days since last order",
        "avg_orders": "Orders", "avg_spend": "Spend", "recommended_action": "Recommended action"}),
        hide_index=True, width="stretch")
    st.caption("R and M are quintile scores (1-5). F uses fixed bands (1 order, 2 orders, 3+) because most buyers order once.")

# --------------------------------------------------------------------- Model
elif page == "5. Purchase prediction":
    st.title("5. Which sessions will convert?")
    st.write(f"Trained on sessions before **{M['train_until']}**, tested on the later **{M['test_sessions']:,}** sessions "
             f"(time-based split). Only signals available **before checkout** are used, so the model cannot see the purchase.")
    c = st.columns(4)
    c[0].metric("XGBoost ROC-AUC", f"{M['xgb_roc_auc']:.3f}", f"{M['xgb_roc_auc'] - M['logit_roc_auc']:+.3f} vs LogReg")
    c[1].metric("XGBoost PR-AUC", f"{M['xgb_pr_auc']:.3f}", f"{M['xgb_pr_auc'] - M['logit_pr_auc']:+.3f} vs LogReg")
    c[2].metric("Base purchase rate", f"{M['test_purchase_rate_pct']:.2f}%")
    c[3].metric("Purchases in top 10% of scores", f"{M['xgb_top10_capture_pct']:.1f}%")
    cv = D["model_curves"]
    a, b = st.columns(2)
    roc = px.line(cv[cv.curve == "ROC"], x="x", y="y", color="model", title="ROC curve",
                  labels={"x": "False positive rate", "y": "True positive rate"})
    roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="grey"))
    a.plotly_chart(roc, width="stretch")
    b.plotly_chart(px.line(cv[cv.curve == "PR"], x="x", y="y", color="model", title="Precision-recall curve",
                           labels={"x": "Recall", "y": "Precision"}), width="stretch")
    a, b = st.columns(2)
    imp = D["shap_importance"].sort_values("mean_abs_shap")
    a.plotly_chart(px.bar(imp, x="mean_abs_shap", y="feature", orientation="h",
                          title="What drives a purchase? (mean |SHAP|)", labels={"mean_abs_shap": "", "feature": ""}),
                   width="stretch")
    g = D["model_gains"]
    b.plotly_chart(px.bar(g, x="decile", y="cumulative_capture_pct", title="Cumulative share of purchases by score decile",
                          labels={"decile": "Decile (1 = highest scores)", "cumulative_capture_pct": "% of purchases"}),
                   width="stretch")

# ----------------------------------------------------------------- Simulator
elif page == "6. What-if revenue simulator":
    st.title("6. What-if revenue simulator")
    st.write("Revenue = sessions × the conversion rate of every step × revenue per purchase. Because the steps multiply, "
             "improvements are combined without double counting.")
    f = D["funnel"]
    opp = D["opportunities"].sort_values("priority")
    base = S["revenue_usd"]
    st.subheader("Ranked fixes (estimate)")
    show = opp[["priority", "step", "current_rate_pct", "benchmark_rate_pct", "benchmark_segment",
                "revenue_gain_if_benchmark_usd"]].copy()
    show["current_rate_pct"] = show["current_rate_pct"].map("{:.1f}%".format)
    show["benchmark_rate_pct"] = show["benchmark_rate_pct"].map("{:.1f}%".format)
    show["revenue_gain_if_benchmark_usd"] = show["revenue_gain_if_benchmark_usd"].map(money)
    st.dataframe(show.rename(columns={
        "priority": "Priority", "step": "Step", "current_rate_pct": "Current conversion",
        "benchmark_rate_pct": "Best segment's conversion", "benchmark_segment": "Best segment",
        "revenue_gain_if_benchmark_usd": "Revenue gain if all traffic matched it"}), hide_index=True, width="stretch")

    st.subheader("Try your own scenario")
    cols = st.columns(len(f) - 1)
    mult = 1.0
    for i, col in enumerate(cols, start=1):
        cur = f.loc[i, "step_conversion"]
        up = col.slider(f"{f.loc[i, 'step']}\n(now {cur:.1f}%)", 0, 30, 0, key=f"s{i}", help="Relative improvement, %")
        mult *= min(cur * (1 + up / 100), 100) / cur if cur else 1
    aov_up = st.slider("Average order value improvement (%)", 0, 30, 0)
    new = base * mult * (1 + aov_up / 100)
    a, b, c = st.columns(3)
    a.metric("Current revenue", money(base))
    b.metric("Scenario revenue", money(new), f"{(new / base - 1) * 100:+.1f}%")
    c.metric("Extra revenue (estimate)", money(new - base))

# --------------------------------------------------------------- A/B planner
elif page == "7. A/B test planner":
    st.title("7. A/B test planner")
    st.write("Before rolling out a fix, test it. This works out how many sessions and days an A/B test needs to "
             "detect a given improvement in one step's conversion.")
    opp = D["opportunities"].sort_values("priority")
    step = st.selectbox("Step to test", opp["step"], index=0)
    row = opp[opp["step"] == step].iloc[0]
    p1 = row["current_rate_pct"] / 100
    a, b, c = st.columns(3)
    mde = a.slider("Smallest relative lift worth detecting (%)", 2, 30, 10)
    alpha = b.selectbox("Significance level (α)", [0.05, 0.01, 0.10], index=0)
    power = c.selectbox("Power (1 - β)", [0.80, 0.90], index=0)
    p2 = min(p1 * (1 + mde / 100), 0.999)
    pbar = (p1 + p2) / 2
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    n = ((za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / (p2 - p1) ** 2
    n = int(np.ceil(n))
    days = 2 * n / row["sessions_entering_per_day"]
    x = st.columns(4)
    x[0].metric("Current conversion", f"{p1 * 100:.1f}%")
    x[1].metric("Target conversion", f"{p2 * 100:.1f}%")
    x[2].metric("Sessions per group", f"{n:,}")
    x[3].metric("Test duration", f"{days:.0f} days")
    st.markdown(f"""
**Hypotheses.** H₀: the change does not alter {step.lower()} conversion (p = {p1 * 100:.1f}%).
H₁: it moves conversion to {p2 * 100:.1f}% or more.
Split traffic 50/50; about **{row['sessions_entering_per_day']:,.0f}** sessions a day reach this step.
Run for at least **{max(days, 7):.0f} days** (and a full week minimum) and stop only at the planned sample size.
""")
    st.caption("This is a test design. No experiment was run on real customers.")
