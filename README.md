# Zippto-Night-Owl
An end-to-end analytics pipeline, DuckDB SQL engine, statistical A/B test readout, and interactive Streamlit dashboard built to answer one core business question for Zippto.
This repository fulfills all mandatory requirements (M1–M7) and bonus features from the project brief using ~300,000+ raw orders over 16 weeks, a mixed-format cost sheet, and a randomized free-delivery experiment across 4 cities (Bengaluru, Mumbai, Gurugram, and Hyderabad).

---
## Project Structure

```
zippto-night-owl/
├── app.py                # Interactive Streamlit dashboard (M1–M7 + Bonus tabs)
├── pipeline.py           # Data ingestion, M1 cleaning audit, M2 unit economics & DuckDB prep
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation & verified answers
└── data/                 # Extracted Zippto Night Owl dataset (7 files)
    ├── orders.zip
    ├── customers.csv
    ├── stores.csv
    ├── riders.csv
    ├── experiment_assignment.csv
    ├── cost_rider_by_hour.csv

```
---

##  Install dependencies:
```
pip install -r requirements.txt
```

##  Run the Streamlit dashboard:
```
streamlit run app.py
```
## Computed Answers to the 12 Business Questions (from Uploaded Dataset)

| # | Question | Verified Answer |
| :--- | :--- | :--- |
| **1** | Cleaned delivered orders (all 16 weeks) | **316,981** |
| **2** | Net GMV by city since launch (ranked) | 1. **Bengaluru:** ₹32,123,771.74<br>2. **Mumbai:** ₹29,164,027.49<br>3. **Gurugram:** ₹17,017,372.66<br>4. **Hyderabad:** ₹16,815,852.52 |
| **3** | Night share of orders since launch (%) | **16.89%** (29,343 / 173,726) |
| **4** | AOV (GMV) since launch | **Night:** ₹475.08 · **Day:** ₹575.30 |
| **5** | On-time % since launch | **Night:** 80.31% · **Day:** 66.58% |
| **6** | Contribution margin per order since launch *(incl. 16 night-enabled stores × 56 nights × ₹2,300 = ₹2,060,800)* | **Night:** ₹-21.52 · **Day:** ₹97.17 |
| **7** | City with most negative CM per night order | **Hyderabad:** ₹-52.14 *(Gurugram ₹-50.65, Mumbai ₹-9.41, Bengaluru ₹-1.77)* |
| **8** | Night repeat rate (2+ night orders since launch) | **85.72%** (7,687 / 8,968 customers) |
| **9** | Refund rate (refunded GMV as % of GMV) | **Night:** 2.72% · **Day:** 1.81% |
| **10** | Duplicate order rows removed (by `order_id`) | **3,702** |
| **11** | Raw rows with timestamps in UTC (`Z`) | **102,224** |
| **12** | Experiment: night orders per assigned user & % lift | **Control:** 0.6501 (13,589 / 20,902)<br>**Free Delivery:** 0.7467 (15,754 / 21,098)<br>**Lift:** +14.85% |

---

##  Requirements Covered (M1–M7)
### M1 — Data Quality Audit: 
Counts and fixes for mixed UTC (legacy_pos, trailing Z) vs IST timestamps, duplicate order_id rows, inconsistent city spellings (Bombay, Bangalore, BLR, Gurgaon, Hyd), negative GMV refund rows (*-R suffix), test orders (is_test == True), and non-delivered rows.

### M2 — Unit Economics: 
Net revenue (22% × (GMV − discount) + delivery fee) minus hourly rider cost (cost_rider_by_hour.csv), packaging (₹7/order), and allocated night store cost (₹2,300/store-night across all 16 night-enabled stores × 56 nights = ₹2,060,800).

## M3 — The 12 Business Questions:
Verified DuckDB SQL queries and answers rendered in expandable cards.

### M4 — Experiment Readout:
Sample Ratio Mismatch (SRM) check, conversion, orders/user, GMV/user, and margin/user with 95% confidence intervals, p-values, and weekly novelty effect plot.

### M5 — Interactive Dashboard: 
Filterable by city, hour band, week start, and experiment group with KPI cards, trend charts, and drill-down table.

### M6 — 1-Page CFO Memo: 
Clear recommendation backed by unit economics, experiment lift, and repeat-rate evidence plus key risks.

### M7 — AI Judgment:
Notes on where AI accelerated work, how outputs were verified, and one real bug caught and corrected.
---

##  Live Deployment

🔗 **Streamlit App**
https://zippto-night-owl-qgfxgfbxlqy6vg6ufeuo4r.streamlit.app/


🔗 **GitHub Repository**
   https://github.com/tirthabrata0407-cloud/Zippto-Night-Owl.git


## 👨‍💻 Author

**Tirtha Brata Das**

Data Science and Machine Learning enthusiast with expertise in building end-to-end analytics solutions and production-grade applications.

- 📧 **Email:** tirthabrata0407@gmail.com
- 🔗 **GitHub:** https://github.com/tirthabrata0407-cloud

