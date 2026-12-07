# DemandIQ

Retail demand forecasting and inventory decision support using Python and machine learning.

## What it does
- Forecasts daily demand for three products with a random forest and calendar features.
- Compares against a weekly seasonal baseline on the final 28 days, without training on that holdout.
- Calculates safety stock and reorder points from lead time and residual uncertainty.
- Provides an interactive dashboard, forecast chart and CSV export.

## Quick start
```bash
python -m pip install -r requirements.txt
streamlit run app.py
pytest -q
```

## Data and methodology
The bundled CSV contains 365 days for three fictional SKUs (1,095 rows), generated with seed 42, weekly and annual seasonality, drift and random noise. It contains no real retailer records. The dashboard reports MAE, RMSE and WAPE computed at runtime, not invented results. After evaluation the model is refitted on all observations.

Safety stock assumes independent daily forecast errors and a normal approximation (z = 1.645). Suggested order restores inventory to the reorder point; it is not a full economic order quantity optimizer. Random forests cannot reliably extrapolate trends. Real deployment requires stockout correction, rolling backtests, supplier variability and cost constraints.

## Layout
- `model.py`: data, forecasting and inventory logic
- `app.py`: Streamlit dashboard
- `data/sales.csv`: synthetic dataset
- `test_model.py`: automated tests
- `.github/workflows/ci.yml`: continuous integration

## Docker
```bash
docker build -t demandiq .
docker run --rm -p 8501:8501 demandiq
```
