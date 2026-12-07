"""Retail demand forecasting and inventory planning."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

DATA = Path(__file__).parent / "data" / "sales.csv"

def load_data():
    return pd.read_csv(DATA, parse_dates=["date"])

def features(dates, origin):
    dates = pd.DatetimeIndex(dates)
    return np.column_stack([(dates - origin).days, dates.dayofweek,
                            np.sin(2*np.pi*dates.dayofyear/365),
                            np.cos(2*np.pi*dates.dayofyear/365)])

def forecast(data, horizon=28):
    if horizon < 1 or len(data) < 60:
        raise ValueError("Need at least 60 observations and a positive horizon")
    data = data.sort_values("date")
    dates, y = data.date, data.units.to_numpy()
    origin = dates.iloc[0]
    x = features(dates, origin)
    split = len(y)-28
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42)
    model.fit(x[:split], y[:split])
    pred = model.predict(x[split:])
    baseline = np.resize(y[split-7:split], len(pred))
    actual = y[split:]
    def scores(p):
        return {"MAE": float(np.mean(abs(actual-p))),
                "RMSE": float(np.sqrt(np.mean((actual-p)**2))),
                "WAPE": float(np.sum(abs(actual-p))/max(1,np.sum(actual)))}
    # Refit only after measuring performance on the holdout
    model.fit(x, y)
    future = pd.date_range(dates.iloc[-1]+pd.Timedelta(days=1), periods=horizon)
    result = pd.DataFrame({"date":future, "forecast":model.predict(features(future,origin))})
    return result, {"model":scores(pred),"seasonal baseline":scores(baseline)}, float(np.std(actual-pred,ddof=1))

def inventory(predicted_daily, error_std, lead_days, stock, z=1.645):
    if min(predicted_daily,error_std,stock,z)<0 or lead_days<1:
        raise ValueError("Inventory inputs must be nonnegative and lead time positive")
    safety = math.ceil(z*error_std*math.sqrt(lead_days))
    reorder = math.ceil(predicted_daily*lead_days+safety)
    return {"safety_stock":safety,"reorder_point":reorder,"suggested_order":max(0,reorder-stock)}
