# NexGen Predictive Delivery Optimizer

This project trains a delay prediction model and serves an interactive Streamlit app with an executive dashboard, a predictive tool, and a data explorer.

## Setup
1. Place the following CSV files in the project root:
   - `orders.csv`
   - `delivery_performance.csv`
   - `routes_distance.csv`
   - `vehicle_fleet.csv`
   - `cost_breakdown.csv`
   - `customer_feedback.csv`
   - `warehouse_inventory.csv`

2. Create a virtual environment (recommended) and install dependencies:
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell
pip install -r requirements.txt
```

## Train the model
Run the training script. It will load/merge data, clean, engineer features, train a RandomForest, report metrics, and save artifacts under `artifacts/`.
```bash
python train_model.py
```
Artifacts created:
- `artifacts/model.pkl` — trained model + preprocessing pipeline (scikit-learn `Pipeline`)
- `artifacts/data_master.csv` — cleaned/merged dataset used by the app
- `artifacts/metadata.json` — feature lists, target name, and metadata

## Run the app
After training, start the Streamlit app:
```bash
streamlit run app.py
```
Open the provided local URL in your browser.

## Pages
- Executive Dashboard: KPIs + 4 Plotly charts.
- Predictive Tool: Input features and predict delay probability.
- Data Explorer: Filter, view, and download data.

## Notes
- The training script tries to infer merge keys and date columns; adjust column names in your CSVs as needed.
- If you add or rename columns, re-run `train_model.py` so metadata stays in sync with the app.
