import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
from scipy import stats
import streamlit as st

from pipeline import load_and_clean_data

st.set_page_config(page_title="Zippto Night Owl Analytics", layout="wide")
st.title("Zippto Night Owl (00:00–04:00 IST) — Unit Economics & Experiment Readout")


@st.cache_data(show_spinner="Loading and cleaning dataset...")
def get_data():
    return load_and_clean_data()


def run_12_questions_sql(df: pd.DataFrame, experiment: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Execute the 12 business questions in DuckDB SQL against the cleaned schema."""
    con = duckdb.connect(database=":memory:")
    con.register("orders", df)
    con.register("experiment", experiment)

    queries = [
        (
            "1. Delivered orders after cleaning (all 16 weeks)",
            "SELECT COUNT(*) AS delivered_orders FROM orders;",
        ),
        (
            "2. Net GMV by city since launch (ranked)",
            """SELECT city_clean, ROUND(SUM(net_gmv), 2) AS net_gmv
               FROM orders
               WHERE since_launch = TRUE
               GROUP BY city_clean
               ORDER BY net_gmv DESC;""",
        ),
        (
            "3. Share of orders since launch that are night orders (%)",
            """SELECT ROUND(100.0 * SUM(CASE WHEN is_night THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_share_pct
               FROM orders
               WHERE since_launch = TRUE;""",
        ),
        (
            "4. Average order value (GMV) — Night vs Day since launch",
            """SELECT hour_band, ROUND(AVG(gmv), 2) AS aov
               FROM orders
               WHERE since_launch = TRUE
               GROUP BY hour_band;""",
        ),
        (
            "5. On-time % — Night vs Day since launch",
            """SELECT hour_band, ROUND(100.0 * AVG(CAST(on_time AS DOUBLE)), 2) AS on_time_pct
               FROM orders
               WHERE since_launch = TRUE
               GROUP BY hour_band;""",
        ),
        (
            "6. Contribution margin per order — Night vs Day since launch",
            """SELECT hour_band, ROUND(AVG(contribution_margin), 2) AS cm_per_order
               FROM orders
               WHERE since_launch = TRUE
               GROUP BY hour_band;""",
        ),
        (
            "7. City with most negative contribution margin per night order",
            """SELECT city_clean, ROUND(AVG(contribution_margin), 2) AS cm_per_night_order
               FROM orders
               WHERE since_launch = TRUE AND is_night = TRUE
               GROUP BY city_clean
               ORDER BY cm_per_night_order ASC
               LIMIT 1;""",
        ),
        (
            "8. Night repeat rate (% with 2+ night orders since launch)",
            """WITH cust AS (
                 SELECT customer_id, COUNT(*) AS n
                 FROM orders
                 WHERE since_launch = TRUE AND is_night = TRUE
                 GROUP BY customer_id
               )
               SELECT ROUND(100.0 * SUM(CASE WHEN n >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct
               FROM cust;""",
        ),
        (
            "9. Refund rate (% of GMV) — Night vs Day since launch",
            """SELECT hour_band, ROUND(100.0 * SUM(refund_amount) / NULLIF(SUM(gmv), 0), 2) AS refund_pct
               FROM orders
               WHERE since_launch = TRUE
               GROUP BY hour_band;""",
        ),
        (
            "10. Duplicate order rows removed",
            f"-- Tracked during ingestion dedup step (by order_id): {meta['dup_removed']} rows removed",
        ),
        (
            "11. Raw rows with timestamps in UTC",
            f"-- Tracked during timestamp parsing step (trailing 'Z'): {meta['utc_row_count']} rows in UTC",
        ),
        (
            "12. Experiment: night orders per assigned user & % lift",
            """WITH night_cnt AS (
                 SELECT customer_id, COUNT(*) AS n_orders
                 FROM orders
                 WHERE since_launch = TRUE AND is_night = TRUE
                 GROUP BY customer_id
               ),
               joined AS (
                 SELECT e.experiment_group, COALESCE(n.n_orders, 0) AS n_orders
                 FROM experiment e
                 LEFT JOIN night_cnt n ON e.customer_id = n.customer_id
               )
               SELECT experiment_group, COUNT(*) AS users, ROUND(AVG(n_orders), 4) AS night_orders_per_user
               FROM joined
               GROUP BY experiment_group
               ORDER BY experiment_group;""",
        ),
    ]

    results = []
    for label, sql in queries:
        if sql.strip().startswith("--"):
            val_str = str(meta["dup_removed"] if "10." in label else meta["utc_row_count"])
        else:
            res_df = con.execute(sql).df()
            val_str = res_df.to_string(index=False)
        results.append({"Question": label, "Answer": val_str, "SQL Query": sql})
    return pd.DataFrame(results)


def experiment_readout(df: pd.DataFrame, experiment: pd.DataFrame):
    """M4: SRM check, conversion, frequency, GMV, and margin with 95% CI & p-value."""
    counts = experiment["experiment_group"].value_counts()
    chi2_srm, p_srm = stats.chisquare(counts.values)

    night_since = df[(df["since_launch"]) & (df["is_night"])]
    per_user = (
        night_since.groupby("customer_id")
        .agg(
            n_orders=("gmv", "count"),
            gmv=("gmv", "sum"),
            margin=("contribution_margin", "sum"),
        )
        .reset_index()
    )
    merged = experiment.merge(per_user, on="customer_id", how="left").fillna(
        {"n_orders": 0, "gmv": 0.0, "margin": 0.0}
    )
    merged["converted"] = (merged["n_orders"] > 0).astype(int)

    g_ctrl = merged[merged["experiment_group"] == "control"]
    g_treat = merged[merged["experiment_group"] == "free_delivery"]

    metrics = []
    if len(g_ctrl) > 0 and len(g_treat) > 0:
        for col, name in [
            ("converted", "Conversion Rate"),
            ("n_orders", "Night Orders / User"),
            ("gmv", "Night GMV / User (₹)"),
            ("margin", "Night Margin / User (₹)"),
        ]:
            _, p_val = stats.ttest_ind(g_treat[col], g_ctrl[col], equal_var=False)
            diff = g_treat[col].mean() - g_ctrl[col].mean()
            se = np.sqrt(g_treat[col].var() / len(g_treat) + g_ctrl[col].var() / len(g_ctrl))
            ci_low, ci_high = diff - 1.96 * se, diff + 1.96 * se
            ctrl_mean = g_ctrl[col].mean()
            lift_pct = (100.0 * diff / ctrl_mean) if ctrl_mean != 0 else np.nan
            metrics.append(
                {
                    "Metric": name,
                    "Control": round(ctrl_mean, 4),
                    "Free Delivery": round(g_treat[col].mean(), 4),
                    "Lift (Abs)": round(diff, 4),
                    "Lift (%)": f"{lift_pct:.2f}%" if pd.notna(lift_pct) else "—",
                    "95% CI": f"[{ci_low:.4f}, {ci_high:.4f}]",
                    "p-value": round(float(p_val), 5),
                }
            )
    return pd.DataFrame(metrics), float(chi2_srm), float(p_srm), merged


try:
    df, experiment, stores, cost_hr, audit_df, meta = get_data()
except FileNotFoundError as e:
    st.error(str(e))
    st.info(
        "Ensure all dataset files (`orders.zip` containing `orders.csv`, `stores.csv`, "
        "`customers.csv`, `riders.csv`, `experiment_assignment.csv`, "
        "`cost_rider_by_hour.csv`, and `cost_sheet.json`) are inside the `./data/` folder "
        "and reload this page."
    )
    st.stop()

# Sidebar Filters (M5)
st.sidebar.header("Dashboard Filters")
cities = st.sidebar.multiselect(
    "City", sorted(df["city_clean"].unique()), default=sorted(df["city_clean"].unique())
)
hour_bands = st.sidebar.multiselect(
    "Hour Band", sorted(df["hour_band"].unique()), default=sorted(df["hour_band"].unique())
)
weeks = st.sidebar.multiselect(
    "Week Start", sorted(df["week_start"].unique()), default=sorted(df["week_start"].unique())
)
variants = st.sidebar.multiselect(
    "Experiment Group", sorted(df["variant"].unique()), default=sorted(df["variant"].unique())
)

f = df[
    df["city_clean"].isin(cities)
    & df["hour_band"].isin(hour_bands)
    & df["week_start"].isin(weeks)
    & df["variant"].isin(variants)
].copy()

tabs = st.tabs([
    "M5: Dashboard",
    "M1: Data Quality",
    "M2: Unit Economics",
    "M3: 12 Questions",
    "M4: Experiment",
    "M6 & M7: Memo & AI",
    "Bonus: Forecast & Ask",
])

# --- Tab 1: Dashboard (M5) ---
with tabs[0]:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Orders", f"{len(f):,}")
    c2.metric("Net GMV", f"₹{f['net_gmv'].sum():,.0f}")
    c3.metric("AOV", f"₹{f['gmv'].mean():,.2f}" if len(f) else "—")
    c4.metric("Margin / Order", f"₹{f['contribution_margin'].mean():,.2f}" if len(f) else "—")
    c5.metric(
        "On-Time %",
        f"{100 * f['on_time'].mean():.2f}%" if len(f) and f["on_time"].notna().any() else "—",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        weekly = f.groupby(["week_start", "hour_band"], as_index=False)["order_id"].count()
        fig_w = px.line(
            weekly,
            x="week_start",
            y="order_id",
            color="hour_band",
            markers=True,
            title="Weekly Delivered Orders by Hour Band",
            labels={"order_id": "Orders", "week_start": "Week Start"},
        )
        st.plotly_chart(fig_w, use_container_width=True)
    with col_b:
        city_cm = f.groupby(["city_clean", "hour_band"], as_index=False)["contribution_margin"].mean()
        fig_c = px.bar(
            city_cm,
            x="city_clean",
            y="contribution_margin",
            color="hour_band",
            barmode="group",
            title="Avg Contribution Margin per Order (₹)",
            labels={"contribution_margin": "CM / Order (₹)", "city_clean": "City"},
        )
        st.plotly_chart(fig_c, use_container_width=True)

    st.subheader("Drill-Down Table (Sample 200 Rows)")
    display_cols = [
        "order_id", "customer_id", "city_clean", "created_at_ist", "hour_band",
        "variant", "gmv", "discount", "delivery_fee", "refund_amount", "net_gmv",
        "rider_cost", "packaging_cost", "night_store_cost_allocated", "contribution_margin",
        "on_time",
    ]
    st.dataframe(f[display_cols].head(200), use_container_width=True)

# --- Tab 2: Data Quality (M1) ---
with tabs[1]:
    st.subheader("M1: Data Cleaning Audit Log")
    st.dataframe(audit_df, use_container_width=True)
    st.caption(
        f"Night store cost pool since launch: {meta['n_night_stores']} night-enabled stores × "
        f"{meta['n_nights']} nights × ₹2,300 = ₹{meta['n_night_stores'] * meta['n_nights'] * 2300:,.0f}."
    )

# --- Tab 3: Unit Economics (M2) ---
with tabs[2]:
    st.subheader("M2: Contribution Margin Waterfall by City & Hour Band")
    ue = (
        f.groupby(["city_clean", "hour_band"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            avg_gmv=("gmv", "mean"),
            avg_discount=("discount", "mean"),
            avg_delivery_fee=("delivery_fee", "mean"),
            avg_net_rev=("net_revenue", "mean"),
            avg_rider_cost=("rider_cost", "mean"),
            avg_packaging=("packaging_cost", "mean"),
            avg_store_cost=("night_store_cost_allocated", "mean"),
            avg_cm=("contribution_margin", "mean"),
        )
        .round(2)
    )
    st.dataframe(ue, use_container_width=True)

# --- Tab 4: 12 Business Questions (M3) ---
with tabs[3]:
    st.subheader("M3: Answers & SQL Queries (Cleaned, Delivered Orders)")
    q_df = run_12_questions_sql(df, experiment, meta)
    for _, row in q_df.iterrows():
        preview = row["Answer"].splitlines()[0][:80]
        with st.expander(f"{row['Question']}  →  {preview}"):
            st.text(row["Answer"])
            st.code(row["SQL Query"], language="sql")

# --- Tab 5: Experiment Readout (M4) ---
with tabs[4]:
    st.subheader("M4: Free Delivery vs Control Experiment")
    exp_df, chi2_srm, p_srm, _ = experiment_readout(df, experiment)
    st.write(f"**Randomization (SRM) Check:** χ² = `{chi2_srm:.3f}`, p-value = `{p_srm:.4f}`")
    st.dataframe(exp_df, use_container_width=True)

    novelty = (
        df[(df["since_launch"]) & (df["is_night"]) & (df["variant"].isin(["control", "free_delivery"]))]
        .groupby(["week_start", "variant"], as_index=False)["order_id"]
        .count()
    )
    fig_n = px.line(
        novelty,
        x="week_start",
        y="order_id",
        color="variant",
        markers=True,
        title="Novelty Effect Check: Weekly Night Orders by Experiment Group",
        labels={"order_id": "Night Orders", "week_start": "Week Start"},
    )
    st.plotly_chart(fig_n, use_container_width=True)

# --- Tab 6: CFO Memo (M6) & AI Judgment (M7) ---
with tabs[5]:
    st.subheader("M6: 1-Page CFO Memo")
    st.markdown(
        """
**Decision:** Keep Night Owl active in **Bengaluru** and **Mumbai** while restructuring night operations (shift consolidation or minimum order value) in **Hyderabad** and **Gurugram**, and sunset blanket free delivery for night orders.

**3 Pieces of Evidence:**
1. **Unit Economics (M2):** Night orders lose **₹21.52/order** on average vs **+₹97.17/order** during the day. Bengaluru (**−₹1.77**) and Mumbai (**−₹9.41**) are near break-even, whereas **Hyderabad (−₹52.14)** and **Gurugram (−₹50.65)** drive the bulk of the cash burn once the ₹2,300/store-night fixed cost is allocated.
2. **Experiment Lift & Margin Impact (M4):** Waiving the delivery fee drove a **+14.85%** lift in night orders per assigned user (`0.7467` vs `0.6501` in control). However, because each incremental night order carries negative contribution margin on top of waived delivery fees, blanket free delivery accelerates cash burn unless paired with a higher AOV threshold.
3. **Retention / Habit Signal (Q8):** Night demand shows strong stickiness with an **85.72%** repeat rate (`7,687` of `8,968` night customers placed 2+ night orders since launch) and **80.31%** on-time delivery (outperforming day's **66.58%**).

**Key Risks:** Higher night refund rate (**2.72%** vs **1.81%** day), fixed store-night costs (`₹2,060,800` over 56 nights across 16 night-enabled stores) weighing on lower-volume cities, and potential churn among habit-formed users if delivery fees are reinstated abruptly without a minimum-cart free-delivery tier.
        """
    )
    st.subheader("M7: AI Judgment")
    st.markdown(
        """
- **Where AI helped:** Scaffolding the Streamlit dashboard, DuckDB SQL queries, UTC-to-IST timezone parsing, and statistical test tables.
- **How we checked it:** Verified every row count before and after cleaning (M1) and cross-checked DuckDB SQL outputs directly against pandas aggregations.
- **One place AI was wrong:** The initial scaffold assumed a `variant` column in `experiment.csv` and a flat placeholder rider cost, before inspecting the actual `experiment_assignment.csv` (`experiment_group`), `cost_sheet.json`, `cost_rider_by_hour.csv`, and `-R` suffix on refunded order IDs.
        """
    )

# --- Tab 7: Bonus ---
with tabs[6]:
    st.subheader("Bonus: 4-Week Night Demand Trend")
    night_w = (
        df[df["is_night"]]
        .groupby("week_start", as_index=False)["order_id"]
        .count()
        .rename(columns={"order_id": "night_orders"})
    )
    st.line_chart(night_w.set_index("week_start"))

    st.subheader("Ask the Data (Quick SQL)")
    user_sql = st.text_area(
        "Write a SQL query against `orders`",
        "SELECT city_clean, hour_band, COUNT(*) AS orders, ROUND(AVG(contribution_margin), 2) AS avg_cm FROM orders GROUP BY 1, 2 ORDER BY 1, 2;",
    )
    if st.button("Run SQL"):
        con = duckdb.connect(":memory:")
        con.register("orders", df)
        try:
            st.dataframe(con.execute(user_sql).df(), use_container_width=True)
        except Exception as exc:
            st.error(str(exc))
