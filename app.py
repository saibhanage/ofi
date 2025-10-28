import os
import json
import io
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

# --- CONSTANTS ---
ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.pkl")
MASTER_DF_PATH = os.path.join(ARTIFACTS_DIR, "data_master.csv")
META_PATH = os.path.join(ARTIFACTS_DIR, "metadata.json")

# --- PAGE CONFIG ---
st.set_page_config(page_title="🚚 NexGen Predictive Delivery Optimizer", layout="wide")
st.title("🚚 NexGen Predictive Delivery Optimizer")

# --- LOAD ASSETS ---
@st.cache_data(show_spinner="Loading assets...")
def load_assets():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(MASTER_DF_PATH) and os.path.exists(META_PATH)):
        st.error(f"Error: Missing required artifact files in '{ARTIFACTS_DIR}' directory.")
        st.info("Please run the training script to generate model.pkl, data_master.csv, and metadata.json.")
        st.stop()
        
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(MASTER_DF_PATH)
    return model, df, meta

model, df, meta = load_assets()

# --- HELPER FUNCTION ---
def safe_pct(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) * 100.0 if float(denominator) != 0 else 0.0

# --- SIDEBAR NAVIGATION ---
page = st.sidebar.radio("Navigate", ["Executive Dashboard", "Predictive Tool", "Data Explorer"]) 

# --- PAGE 1: EXECUTIVE DASHBOARD ---
if page == "Executive Dashboard":
    # KPIs
    total_orders = len(df)
    on_time_pct = 100.0 - safe_pct(df["is_delayed"].sum(), total_orders)
    avg_rating_col = "Customer_Rating" if "Customer_Rating" in df.columns else None
    avg_rating = df[avg_rating_col].mean() if avg_rating_col else np.nan

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Orders", f"{total_orders:,}")
    c2.metric("On-Time Delivery %", f"{on_time_pct:.1f}%")
    c3.metric("Average Customer Rating", f"{avg_rating:.2f}" if not np.isnan(avg_rating) else "N/A")

    st.markdown("---")
    # Visualizations
    col_left, col_right = st.columns(2)

    # Delay Rate by Carrier
    carrier_col = "Carrier_Assignment" if "Carrier_Assignment" in df.columns else ("Carrier" if "Carrier" in df.columns else None)
    if carrier_col:
        delay_by_carrier = df.groupby(carrier_col)["is_delayed"].mean().reset_index()
        delay_by_carrier["Delay_Rate"] = delay_by_carrier["is_delayed"] * 100
        fig1 = px.bar(delay_by_carrier, x=carrier_col, y="Delay_Rate", title="Delay Rate by Carrier", labels={"Delay_Rate": "Delay Rate (%)"})
        col_left.plotly_chart(fig1, use_container_width=True)
    else:
        col_left.info("Carrier column not found.")

    # Delivery Status Breakdown
    status_col = "Delivery_Status" if "Delivery_Status" in df.columns else None
    if status_col:
        status_counts = df[status_col].value_counts().reset_index()
        status_counts.columns = [status_col, "Count"]
        fig2 = px.pie(status_counts, names=status_col, values="Count", title="Delivery Status Breakdown")
        col_right.plotly_chart(fig2, use_container_width=True)
    else:
        fallback = pd.DataFrame({"Status": ["On-Time", "Delayed"], "Count": [int((df["is_delayed"]==0).sum()), int((df["is_delayed"]==1).sum())]})
        fig2 = px.pie(fallback, names="Status", values="Count", title="Delivery Status Breakdown")
        col_right.plotly_chart(fig2, use_container_width=True)

    # Second row
    col_left2, col_right2 = st.columns(2)

    

    # Customer Ratings Over Time
    
    # Flexible check for date column
    date_col = None
    for c in ["Actual_Delivery_Date", "Delivered_At", "Delivery_Date", "Date", "Order_Date", "Feedback_Date"]:
        if c in df.columns:
            date_col = c
            break
            
    rating_col = "Customer_Rating" if "Customer_Rating" in df.columns else None
    
    if date_col and rating_col:
        tmp = df[[date_col, rating_col]].copy()
        tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
        tmp = tmp.dropna(subset=[date_col])
        if not tmp.empty:
            tmp = tmp.set_index(date_col).resample("W").mean(numeric_only=True).reset_index()
            fig4 = px.line(tmp, x=date_col, y=rating_col, title="Customer Ratings Over Time (Weekly)")
            col_right2.plotly_chart(fig4, use_container_width=True)
        else:
            col_right2.info("No valid date/rating data found for time series.")
    else:
        col_right2.info("Date or Customer_Rating column not found for time series.")

# --- PAGE 2: PREDICTIVE TOOL ---
elif page == "Predictive Tool":
    st.header("🔮 Delay Risk Predictor")
    st.write("Select order parameters to predict the risk of delay.")

    feature_order = meta.get("feature_order", [])
    training_features = [f for f in feature_order if f != meta.get("target")]

    inputs = {}
    
    if not training_features:
        st.error("Model metadata is empty. The 'Predictive Tool' cannot be built.")
        st.info("This is likely because the `train_model.py` script failed to save the feature list. Please re-run the training.")
    else:
        max_cols = 3
        cols = st.columns(max_cols)
        col_idx = 0

        for feat in training_features:
            if feat not in df.columns:
                continue 
            
            current_col = cols[col_idx]
            series = df[feat]
            
            if feat in meta.get("categorical_features", []) or series.dtype == 'object':
                options = sorted(series.dropna().unique().tolist())
                
                # --- THIS IS THE FIX ---
                # Safely create the selectbox, handling empty options
                if options:
                    inputs[feat] = current_col.selectbox(feat, options=options, index=0)
                else:
                    inputs[feat] = current_col.selectbox(feat, options=options, index=None, placeholder=f"No options for {feat}", disabled=True)
            
            else:
                finite_series = series[np.isfinite(series.astype(float))]
                if not finite_series.empty:
                    val_min = float(finite_series.min())
                    val_max = float(finite_series.max())
                    default_val = float(finite_series.median())
                else:
                    val_min, val_max, default_val = 0.0, 100.0, 50.0 
                
                inputs[feat] = current_col.slider(feat, min_value=val_min, max_value=val_max, value=default_val)
            
            col_idx = (col_idx + 1) % max_cols

        st.markdown("---")
        if st.button("Predict Delay Risk", type="primary"):
            try:
                data_for_df = {f: inputs.get(f, np.nan) for f in training_features}
                x_input = pd.DataFrame([data_for_df])
                x_input = x_input[training_features]
                
                proba = model.predict_proba(x_input)[:, 1][0]
                pct = proba * 100
                
                if pct >= 50:
                    st.error(f"High Delay Risk: {pct:.1f}% Probability")
                    st.write("**Recommended Action:** Proactively notify the customer, consider a faster carrier, or check route for issues.")
                else:
                    st.success(f"Low Delay Risk: {pct:.1f}% Probability")
                    st.write("**Recommended Action:** Proceed as planned. No immediate action required.")
                    
            except Exception as e:
                st.exception(e)

# --- PAGE 3: DATA EXPLORER ---
elif page == "Data Explorer":
    st.header("Data Explorer")

    filter_cols = []
    for c in ["Carrier_Assignment", "Carrier", "Priority_Level", "Origin", "Destination", "Vehicle_Type"]:
        if c in df.columns:
            filter_cols.append(c)

    filters = {}
    
    if filter_cols:
        filter_layout = st.columns(min(len(filter_cols), 3))
        col_idx = 0
        
        for c in filter_cols:
            options = sorted(df[c].dropna().unique().tolist())
            selected = filter_layout[col_idx].multiselect(f"Filter by {c}", options, default=None)
            if selected:
                filters[c] = selected
            col_idx = (col_idx + 1) % len(filter_layout)

    filtered_df = df.copy()
    for c, vals in filters.items():
        filtered_df = filtered_df[filtered_df[c].isin(vals)]

    st.dataframe(filtered_df, use_container_width=True)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Filtered Data (CSV)", data=csv_bytes, file_name="filtered_data.csv", mime="text/csv")