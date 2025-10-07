"""Train a baseline time-series model (SARIMAX) on monthly aggregated crime counts.

Outputs:
- models/baseline_sarimax.pkl
- reports/metrics.json
- reports/forecast_plot.png
"""
from pathlib import Path
import pandas as pd
import numpy as np
import json
import joblib
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error
import numpy as _np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
MODELS_DIR = ROOT / 'models'
REPORTS_DIR = ROOT / 'reports'


def load_data(path=DATA_DIR / 'monthly_global.csv'):
    df = pd.read_csv(path, parse_dates=['ds'])
    df = df.sort_values('ds')
    df = df.set_index('ds')
    return df['y']


def train_sarimax(series, order=(1,1,1), seasonal_order=(0,1,1,12)):
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    return res


def forecast_and_eval(res, series, steps=12):
    start = series.index[-1] + pd.offsets.MonthBegin(1)
    pred = res.get_forecast(steps=steps)
    pred_index = pd.date_range(start=start, periods=steps, freq='MS')
    y_pred = pred.predicted_mean
    # For evaluation, if actuals available, compare on overlap
    # Here we'll compute in-sample MAE/RMSE
    fitted = res.fittedvalues
    mae = mean_absolute_error(series.iloc[1:], fitted.iloc[1:])
    rmse = float(_np.sqrt(_np.mean((_np.array(series.iloc[1:]) - _np.array(fitted.iloc[1:]))**2)))
    return pred_index, y_pred, {'mae': float(mae), 'rmse': float(rmse)}


def save_results(res, preds_index, preds, metrics):
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / 'baseline_sarimax.pkl'
    joblib.dump(res, model_path)
    (REPORTS_DIR / 'metrics.json').write_text(json.dumps(metrics, indent=2))

    # plot
    plt.figure(figsize=(10,5))
    series = res.model.endog
    idx = res.model.data.row_labels
    plt.plot(idx, series, label='actual')
    # fitted
    fitted = res.fittedvalues
    plt.plot(idx, fitted, label='fitted')
    plt.plot(preds_index, preds, label='forecast')
    plt.legend()
    plt.title('Baseline SARIMAX - actual / fitted / forecast')
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'forecast_plot.png')


if __name__ == '__main__':
    print('Loading data...')
    series = load_data()
    print('Series length:', len(series))
    print('Training SARIMAX...')
    res = train_sarimax(series)
    print(res.summary())
    print('Forecasting and evaluating...')
    preds_index, preds, metrics = forecast_and_eval(res, series, steps=12)
    print('Metrics:', metrics)
    save_results(res, preds_index, preds, metrics)
    print('Saved model and reports.')
