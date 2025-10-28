import os
import json
import warnings
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

DATA_FILES = {
    "orders": "orders.csv",
    "delivery_performance": "delivery_performance.csv",
    "routes_distance": "routes_distance.csv",
    "vehicle_fleet": "vehicle_fleet.csv",
    "cost_breakdown": "cost_breakdown.csv",
    "customer_feedback": "customer_feedback.csv",
    "warehouse_inventory": "warehouse_inventory.csv",
}

OUTPUT_DIR = "artifacts"
MODEL_PATH = os.path.join(OUTPUT_DIR, "model.pkl")
MASTER_DF_PATH = os.path.join(OUTPUT_DIR, "data_master.csv")
META_PATH = os.path.join(OUTPUT_DIR, "metadata.json")


def load_csvs() -> dict:
    """Loads all 7 CSVs into a dictionary of DataFrames."""
    dfs = {}
    print("--- Loading Data ---")
    for key, fname in DATA_FILES.items():
        if not os.path.exists(fname):
            raise FileNotFoundError(f"Required file not found: {fname}")
        df = pd.read_csv(fname)
        # Normalize column names: strip spaces
        df.columns = [c.strip() for c in df.columns]
        dfs[key] = df
        print(f"Loaded {key}: {fname} (Shape: {df.shape})")
    print("----------------------\n")
    return dfs


def find_first_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Find the first matching column name from a list of candidates."""
    present_cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in present_cols:
            return present_cols[cand.lower()]
    return None


def coerce_to_datetime(df: pd.DataFrame, cols: List[str]) -> None:
    """Convert specified columns to datetime, coercing errors."""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")


def coerce_numeric(df: pd.DataFrame, cols: List[str]) -> None:
    """Convert specified columns to numeric, coercing errors."""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")


def merge_data(dfs: dict) -> pd.DataFrame:
    """Merges all DataFrames into a single master DataFrame."""
    print("--- Merging Data ---")
    
    # Get copies to avoid modifying originals
    orders = dfs.get("orders").copy()
    dp = dfs.get("delivery_performance").copy()
    rd = dfs.get("routes_distance").copy()
    vf = dfs.get("vehicle_fleet").copy()
    cb = dfs.get("cost_breakdown").copy()
    cf = dfs.get("customer_feedback").copy()
    wi = dfs.get("warehouse_inventory").copy()

    # --- Identify Merge Keys ---
    order_key = find_first_column(orders, ["Order_ID", "OrderId", "order_id"])
    if not order_key:
        raise ValueError("Could not find a valid 'Order_ID' in orders.csv")

    route_key = find_first_column(orders, ["Route_ID", "RouteId", "route_id"])
    vehicle_key = find_first_column(orders, ["Vehicle_ID", "VehicleId", "vehicle_id"])

    # --- 1. Merge Orders + Delivery Performance ---
    dp_order_key = find_first_column(dp, ["Order_ID", "OrderId", "order_id"]) or order_key
    merged = orders.merge(dp, left_on=order_key, right_on=dp_order_key, how="left", suffixes=("", "_dp"))
    print(f"Merged Orders + Delivery Performance. Shape: {merged.shape}")

    # --- 2. Merge Routes (Robust Logic) ---
    if find_first_column(rd, [order_key]):
        merged = merged.merge(rd, on=order_key, how="left", suffixes=("", "_rd"))
        print(f"Merged Routes on Order_ID. Shape: {merged.shape}")
    elif route_key and find_first_column(rd, [route_key]):
        merged = merged.merge(rd, on=route_key, how="left", suffixes=("", "_rd"))
        print(f"Merged Routes on Route_ID. Shape: {merged.shape}")
    else:
        print("Warning: Could not merge routes_distance.csv. 'Distance' may be missing.")

    # --- 3. Merge Vehicle ---
    if vehicle_key and find_first_column(vf, [vehicle_key]):
        merged = merged.merge(vf, on=vehicle_key, how="left", suffixes=("", "_vf"))
        print(f"Merged Vehicle Fleet. Shape: {merged.shape}")

    # --- 4. Merge Costs ---
    if find_first_column(cb, [order_key]):
        merged = merged.merge(cb, on=order_key, how="left", suffixes=("", "_cb"))
        print(f"Merged Costs on Order_ID. Shape: {merged.shape}")
    elif route_key and find_first_column(cb, [route_key]):
        merged = merged.merge(cb, on=route_key, how="left", suffixes=("", "_cb"))
        print(f"Merged Costs on Route_ID. Shape: {merged.shape}")

    # --- 5. Merge Customer Feedback ---
    if find_first_column(cf, [order_key]):
        merged = merged.merge(cf, on=order_key, how="left", suffixes=("", "_cf"))
        print(f"Merged Customer Feedback. Shape: {merged.shape}")

    # --- 6. Merge Warehouse Inventory (Optional) ---
    prod_key = find_first_column(orders, ["Product_ID", "SKU", "Item_ID"])
    if prod_key and find_first_column(wi, [prod_key]):
        merged = merged.merge(wi, on=prod_key, how="left", suffixes=("", "_wi"))
        print(f"Merged Warehouse Inventory. Shape: {merged.shape}")

    # --- 7. Create Target Variable 'is_delayed' (FIXED LOGIC) ---
    # Use 'Delivery_Status' as the single source of truth.
    status_col = find_first_column(merged, ["Delivery_Status"])

    if status_col:
        print(f"Calculating 'is_delayed' using '{status_col}' column.")
        # Set 'is_delayed' to 0 if status is 'On-Time', otherwise set to 1
        merged["is_delayed"] = merged[status_col].apply(
            lambda x: 0 if str(x) == 'On-Time' else 1
        ).astype(int)
    else:
        # Fallback if 'Delivery_Status' is missing
        print(f"Warning: 'Delivery_Status' not found. Falling back to 'Days' columns.")
        promised_days_col = find_first_column(merged, ["Promised_Delivery_Days"])
        actual_days_col = find_first_column(merged, ["Actual_Delivery_Days"])
        if promised_days_col and actual_days_col:
            coerce_numeric(merged, [promised_days_col, actual_days_col])
            merged["is_delayed"] = (merged[actual_days_col] > merged[promised_days_col]).astype(float).fillna(0.0).astype(int)
        else:
            print("Error: Cannot determine 'is_delayed'. Defaulting to 0.")
            merged["is_delayed"] = 0

    # --- 8. Rename Columns for App Compatibility ---
    rename_map = {
        "Delivery_Cost_INR": "Delivery_Cost",
        "Carrier": "Carrier_Assignment"
    }
    actual_rename = {}
    for old_name, new_name in rename_map.items():
        if old_name in merged.columns and new_name not in merged.columns:
            actual_rename[old_name] = new_name
    
    if actual_rename:
        merged = merged.rename(columns=actual_rename)
        print(f"Renamed columns: {actual_rename}")

    print("----------------------\n")
    return merged


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fills missing values for numeric and categorical features."""
    print("--- Cleaning Data ---")
    target = "is_delayed"
    
    # Separate features and target
    y = df[target].fillna(0).astype(int)
    X = df.drop(columns=[target], errors="ignore")

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number, 'datetime', 'timedelta']).columns.tolist()

    # Fill missing values
    for c in numeric_cols:
        median_val = X[c].median()
        X[c] = X[c].fillna(median_val)
        
    for c in categorical_cols:
        # Fill with mode, or "Unknown" if mode is empty (e.g., all-NaN column)
        mode_val = X[c].mode().iloc[0] if not X[c].mode().empty else "Unknown"
        X[c] = X[c].fillna(mode_val)

    print(f"Filled NaNs for {len(numeric_cols)} numeric and {len(categorical_cols)} categorical cols.")
    print("---------------------\n")
    
    # Re-attach target
    X[target] = y
    return X


def select_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """Selects features for modeling and identifies their types."""
    print("--- Selecting Features ---")
    target = "is_delayed"
    
    # Candidate feature names (must match columns *after* renaming)
    candidates = [
        "Priority_Level",
        "Product_Category",
        "Origin",
        "Destination",
        "Carrier_Assignment", # Use the renamed column
        "Distance",           # Should be present after merge fix
        "Fuel_Consumption",
        "Weather_Impact",
        "Vehicle_Type",
        "Order_Value_INR",
        "Delivery_Cost",      # Use the renamed column
        "Route_ID",
        "Vehicle_ID",
        "Special_Handling",
        "Fuel_Efficiency_Rating",
        "Vehicle_Age",
    ]
    
    available = sorted([c for c in candidates if c in df.columns])

    if not available:
        raise ValueError("No candidate features were found in the cleaned data. Check merge logic and CSVs.")

    print(f"Found {len(available)} features for modeling:")
    print(available)

    X = df[available].copy()
    y = df[target].astype(int)

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number, 'datetime', 'timedelta']).columns.tolist()

    print(f"Numeric: {numeric_cols}")
    print(f"Categorical: {categorical_cols}")
    print("--------------------------\n")

    return X, y, numeric_cols, categorical_cols


def build_pipeline(numeric_cols: List[str], categorical_cols: List[str]) -> Pipeline:
    """Builds the preprocessing and modeling pipeline."""
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="drop",
    )

    model = RandomForestClassifier(
        n_estimators=100, # Reduced for faster training
        max_depth=10,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("clf", model),
    ])
    return pipe


def main():
    """Main function to run the entire data pipeline."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load
    dfs = load_csvs()
    
    # 2. Merge
    merged = merge_data(dfs)
    
    # 3. Clean
    cleaned = clean_data(merged)

    # 4. Persist cleaned master data for the app
    cleaned.to_csv(MASTER_DF_PATH, index=False)
    print(f"\nSaved cleaned data to {MASTER_DF_PATH}")

    # 5. Feature Selection
    X, y, numeric_cols, categorical_cols = select_features(cleaned)
    
    # Check if we have any features
    if X.empty:
        raise ValueError("Feature selection resulted in an empty DataFrame. Check candidates.")

    # 6. Train/test split
    # Use stratification if target is binary and has both classes
    stratify_target = y if y.nunique() == 2 and (y==1).sum() > 1 and (y==0).sum() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_target
    )
    print(f"\n--- Training Model ---")
    print(f"Train set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")

    # 7. Build and train pipeline
    pipeline = build_pipeline(numeric_cols, categorical_cols)
    pipeline.fit(X_train, y_train)
    print("Model training complete.")

    # 8. Evaluate
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n--- Evaluation ---")
    print(f"Model Accuracy: {acc:.4f}")
    print("Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))
    print("--------------------\n")

    # 9. Save model/pipeline
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    # 10. Save metadata
    meta = {
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "feature_order": X.columns.tolist(), # The exact order of features
        "target": "is_delayed",
        "accuracy": acc,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    
    print(f"Saved metadata to {META_PATH}")
    print("\n--- Artifact Generation Complete ---")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n--- SCRIPT FAILED ---")
        print(f"An error occurred: {e}")
        print("Please check the error message and your data files.")
        print("---------------------\n")