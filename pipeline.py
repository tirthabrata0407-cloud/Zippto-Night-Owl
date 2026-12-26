import json
import os
import zipfile
import numpy as np
import pandas as pd

DATA_DIR = "data"
LAUNCH_DATE_IST = pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")

CITY_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}


def load_orders() -> pd.DataFrame:
    """Load orders from data/orders.zip (preferred for GitHub <25 MB limit) or data/orders.csv."""
    zip_path = os.path.join(DATA_DIR, "orders.zip")
    csv_path = os.path.join(DATA_DIR, "orders.csv")

    if os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_members = [
                m for m in zf.namelist()
                if m.endswith(".csv") and not m.startswith("__MACOSX")
            ]
            if not csv_members:
                raise FileNotFoundError(f"No CSV file found inside {zip_path}.")
            with zf.open(csv_members[0]) as f:
                return pd.read_csv(f)

    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    raise FileNotFoundError(
        f"Neither {zip_path} nor {csv_path} was found. "
        "Place orders.zip (containing orders.csv) in the 'data/' folder."
    )


def load_and_clean_data():
    """
    Loads raw datasets from data/ (including data/orders.zip), applies M1 data quality fixes,
    computes M2 unit economics from cost_sheet.json and cost_rider_by_hour.csv, and returns:
    (cleaned_orders, experiment_df, stores_df, cost_rider_by_hour_df, audit_df, meta_dict)
    """
    with open(os.path.join(DATA_DIR, "cost_sheet.json"), "r") as f:
        cost_sheet = json.load(f)

    orders_raw = load_orders()
    stores = pd.read_csv(os.path.join(DATA_DIR, "stores.csv"))
    exp = pd.read_csv(os.path.join(DATA_DIR, "experiment_assignment.csv"))
    cost_hr = pd.read_csv(os.path.join(DATA_DIR, "cost_rider_by_hour.csv"))

    audit_rows = []
    raw_count = len(orders_raw)
    audit_rows.append(
        {
            "Issue": "Raw rows loaded",
            "Rows Affected": raw_count,
            "Before": raw_count,
            "After": raw_count,
            "Fix": "Baseline",
        }
    )

    # 1. Count raw UTC rows (legacy_pos rows ending in 'Z')
    is_utc_raw = orders_raw["created_at"].astype(str).str.endswith("Z")
    utc_raw_count = int(is_utc_raw.sum())
    audit_rows.append(
        {
            "Issue": "UTC timestamps mixed with IST (legacy_pos)",
            "Rows Affected": utc_raw_count,
            "Before": raw_count,
            "After": raw_count,
            "Fix": "Detected trailing 'Z' UTC timestamps and converted to Asia/Kolkata (+05:30)",
        }
    )

    # 2. Deduplicate by order_id
    before_dedup = len(orders_raw)
    df = orders_raw.drop_duplicates(subset=["order_id"], keep="first").copy()
    dup_removed = before_dedup - len(df)
    audit_rows.append(
        {
            "Issue": "Duplicate order rows (by order_id)",
            "Rows Affected": dup_removed,
            "Before": before_dedup,
            "After": len(df),
            "Fix": "Dropped duplicate order_id rows keeping first occurrence",
        }
    )

    # 3. Parse mixed timestamps to IST
    is_utc = df["created_at"].astype(str).str.endswith("Z")
    ts_ist = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, Asia/Kolkata]")
    ts_ist.loc[is_utc] = pd.to_datetime(df.loc[is_utc, "created_at"], utc=True).dt.tz_convert("Asia/Kolkata")
    ts_ist.loc[~is_utc] = pd.to_datetime(df.loc[~is_utc, "created_at"]).dt.tz_localize("Asia/Kolkata")
    df["created_at_ist"] = ts_ist

    # 4. Normalize city spellings
    before_cities = df["city"].nunique(dropna=True)
    df["city_clean"] = df["city"].astype(str).str.strip().str.lower().map(CITY_MAP)
    after_cities = df["city_clean"].nunique(dropna=True)
    changed_cities = int((df["city"] != df["city_clean"]).sum())
    audit_rows.append(
        {
            "Issue": f"Inconsistent city spellings ({before_cities} → {after_cities})",
            "Rows Affected": changed_cities,
            "Before": len(df),
            "After": len(df),
            "Fix": "Mapped Bombay→Mumbai, Bangalore/BLR→Bengaluru, Gurgaon→Gurugram, Hyd→Hyderabad, plus case fixes",
        }
    )

    # 5. Extract refunds (REFUNDED rows have negative gmv and '-R' suffix on order_id)
    ref_rows = df[df["status"] == "REFUNDED"].copy()
    ref_count = len(ref_rows)
    ref_rows["orig_order_id"] = ref_rows["order_id"].astype(str).str.replace(r"-R$", "", regex=True)
    ref_agg = ref_rows.groupby("orig_order_id")["gmv"].sum().abs().rename("refund_amount")
    audit_rows.append(
        {
            "Issue": "Refunds stored as negative GMV rows (*-R)",
            "Rows Affected": ref_count,
            "Before": len(df),
            "After": len(df) - ref_count,
            "Fix": "Stripped '-R' suffix and joined negative refund GMV onto original order_id",
        }
    )

    # 6. Remove test orders
    before_test = len(df)
    test_count = int(df["is_test"].sum())
    df = df[~df["is_test"]].copy()
    audit_rows.append(
        {
            "Issue": "Test orders (is_test == True)",
            "Rows Affected": test_count,
            "Before": before_test,
            "After": len(df),
            "Fix": "Excluded all rows where is_test is True",
        }
    )

    # 7. Filter to DELIVERED
    before_deliv = len(df)
    cleaned = df[df["status"] == "DELIVERED"].copy()
    audit_rows.append(
        {
            "Issue": "Non-delivered orders (CANCELLED / REFUNDED)",
            "Rows Affected": before_deliv - len(cleaned),
            "Before": before_deliv,
            "After": len(cleaned),
            "Fix": "Filtered to status == 'DELIVERED' after joining refund amounts",
        }
    )

    cleaned = cleaned.merge(ref_agg, left_on="order_id", right_index=True, how="left")
    cleaned["refund_amount"] = cleaned["refund_amount"].fillna(0.0)

    # Derived features
    cleaned["hour_ist"] = cleaned["created_at_ist"].dt.hour
    cleaned["is_night"] = (cleaned["hour_ist"] >= 0) & (cleaned["hour_ist"] < 4)
    cleaned["hour_band"] = np.where(cleaned["is_night"], "Night (00:00–04:00)", "Day (04:00–24:00)")
    cleaned["since_launch"] = cleaned["created_at_ist"] >= LAUNCH_DATE_IST
    cleaned["order_date"] = cleaned["created_at_ist"].dt.date
    cleaned["week_start"] = (
        cleaned["created_at_ist"].dt.tz_localize(None).dt.to_period("W").dt.start_time.dt.date
    )
    cleaned["net_gmv"] = cleaned["gmv"] - cleaned["refund_amount"]
    cleaned["on_time"] = cleaned["delivered_minutes"] <= cleaned["promised_minutes"]

    # Unit economics from cost_sheet.json & cost_rider_by_hour.csv
    gm_rate = cost_sheet["gross_margin_on_goods"]          # 0.22
    pkg_cost = cost_sheet["packaging_cost_per_order"]      # 7.0
    store_night_cost = cost_sheet["night_store_cost_per_store_per_night_inr"]  # 2300.0

    cleaned = cleaned.merge(cost_hr, left_on="hour_ist", right_on="hour", how="left")
    cleaned["rider_cost"] = cleaned["rider_cost_per_order"]
    cleaned["packaging_cost"] = pkg_cost
    cleaned["net_revenue"] = gm_rate * (cleaned["gmv"] - cleaned["discount"]) + cleaned["delivery_fee"]

    # Allocate night store cost across all night-enabled store-nights since launch (incl. 0-order nights)
    since_mask = cleaned["since_launch"] & cleaned["is_night"]
    n_nights = (cleaned.loc[since_mask, "order_date"].max() - cleaned.loc[since_mask, "order_date"].min()).days + 1
    night_stores_per_city = stores[stores["night_enabled"]].groupby("city").size()

    cleaned["night_store_cost_allocated"] = 0.0
    for city, n_st in night_stores_per_city.items():
        city_mask = since_mask & (cleaned["city_clean"] == city)
        n_orders = city_mask.sum()
        if n_orders > 0:
            cleaned.loc[city_mask, "night_store_cost_allocated"] = (
                n_st * n_nights * store_night_cost
            ) / n_orders

    cleaned["contribution_margin"] = (
        cleaned["net_revenue"]
        - cleaned["rider_cost"]
        - cleaned["packaging_cost"]
        - cleaned["night_store_cost_allocated"]
    )

    # Merge experiment group
    cleaned = cleaned.merge(
        exp[["customer_id", "experiment_group"]].drop_duplicates("customer_id"),
        on="customer_id",
        how="left",
    )
    cleaned["variant"] = cleaned["experiment_group"].fillna("unassigned")

    meta = {
        "dup_removed": dup_removed,
        "utc_row_count": utc_raw_count,
        "n_nights": n_nights,
        "n_night_stores": int(stores["night_enabled"].sum()),
    }
    return cleaned, exp, stores, cost_hr, pd.DataFrame(audit_rows), meta
