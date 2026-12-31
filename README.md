# ShopFunnel — E-commerce Conversion & Revenue Analytics

**Where is an online store losing revenue, who is it losing, and which fix is worth the most?**

ShopFunnel analyses 360,129 real sessions from the Google Merchandise Store (GA4 sample data in BigQuery)
and turns them into a ranked, revenue-backed action plan, shown in an interactive Streamlit dashboard.

**Author:** Sanjay Nalluri, IIT Kharagpur

🔗 **Live dashboard:** https://shopfunnel-analytics.streamlit.app

---

## The problem

Only about 1 in 90 sessions ends in a purchase. The business does not know where in the journey shoppers leave,
whether some customer groups convert better than others, which customers are worth retaining, or which
improvement would bring in the most money. ShopFunnel answers each of these with data.

## Data

- **Source:** `bigquery-public-data.ga4_obfuscated_sample_ecommerce` (Google Merchandise Store, GA4 export)
- **Period:** 1 Nov 2020 – 31 Jan 2021 (92 days)
- **Scale:** 360,129 sessions · 270,154 users · 4,033 purchase sessions · $307,640 revenue
- Raw GA4 events are turned into one row per session with BigQuery SQL (`sql/01_sessions.sql`):
  CTEs, `UNNEST` of nested event parameters, `ROW_NUMBER()` to remove duplicate purchase events,
  and a window function for each user's session number.

## What the project does

| # | Module | Question answered | Methods |
|---|---|---|---|
| 1 | Funnel | Where do sessions drop off? | 6-step funnel: session → view item → cart → checkout → payment → purchase |
| 2 | Segments | Do device, channel, new vs returning or country convert differently? | Wilson 95% CIs, chi-square, two-proportion z-tests with Holm correction, Cohen's h |
| 3 | Cohorts | Do new users come back? | Weekly first-visit cohorts, retention heatmap, repeat-purchase rate |
| 4 | RFM | Which buyers matter most? | Recency / frequency / monetary scores → 7 segments with recommended actions |
| 5 | Prediction | Which sessions will convert, and why? | Logistic Regression vs XGBoost, time-based split, ROC-AUC, PR-AUC, gains, SHAP |
| 6 | What-if simulator | Which fix is worth the most? | Multiplicative funnel model, benchmark gap to the best real segment |
| 7 | A/B test planner | How long must we test a fix? | Two-proportion sample size and duration at chosen α and power |

## Key findings

- **Biggest drop-off:** 80.3% of sessions that view a product never add it to the cart, and 78.6% of sessions never view a product at all.
- **Device does not matter:** mobile (1.16%), desktop (1.10%) and tablet (1.02%) convert at the same rate (chi-square p = 0.18). Effort should go into the funnel, not a device-specific redesign.
- **Weak retention:** only 4.8% of new users return the following week, and 6.8% of buyers buy again.
- **Customer concentration:** the top 20% of buyers bring 53.1% of revenue. 508 high-value buyers classed "at risk" hold 23.8% of revenue and have not ordered for about 68 days, so they are the first target for a win-back campaign.
- **Prediction:** XGBoost (ROC-AUC 0.966) performs on par with Logistic Regression (0.965), so the simpler model is enough. The top 10% of scored sessions contain 92.1% of purchases; the number of products viewed is the strongest driver (SHAP).
- **Fix first:** the payment step converts at 61.4%, while referral traffic reaches 66.7%. Bringing all traffic to that level is worth about **$26.7k (+8.7%)** over the same period (estimate).
- **Test before rollout:** detecting a 10% lift at the payment step needs 955 sessions per group, about 16 days of traffic.

## Tech stack

BigQuery SQL · Python (pandas, NumPy, SciPy, statsmodels, scikit-learn, XGBoost, SHAP) · Streamlit · Plotly

## Project structure

```
ShopFunnel/
├── sql/01_sessions.sql   # BigQuery: raw GA4 events -> one row per session
├── extract.py            # runs the SQL on BigQuery, saves data/sessions.csv
├── analysis.py           # all 7 modules, writes results to outputs/
├── app.py                # Streamlit dashboard
├── outputs/              # analysis results used by the dashboard
└── requirements.txt
```

## Run it yourself

```bash
pip install -r requirements.txt
python extract.py YOUR_GOOGLE_CLOUD_PROJECT_ID   # needs a free BigQuery sandbox project
python analysis.py
streamlit run app.py
```

## Limitations

- This is Google's obfuscated sample dataset, so it is a case study, not a picture of the live store.
- Some traffic sources are hidden as "(data deleted)" or "<Other>". They are shown in the tables but never used as benchmarks.
- Revenue gains are modelled estimates of what a fix could be worth, not observed sales.
- The A/B planner designs a test; no experiment was run on real customers.
- The sample records almost no purchases in the first days of November, so early-November conversion looks lower than the rest of the period.

## Author

**Sanjay Nalluri**
B.Tech (Hons.) Industrial & Systems Engineering, IIT Kharagpur
GitHub: [SanjayNalluri](https://github.com/SanjayNalluri)
