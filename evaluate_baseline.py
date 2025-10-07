"""Evaluate baseline (global) SARIMAX model with:
- In-sample residual diagnostics
- 12-month rolling-origin backtest (expanding window)
- Final hold-out forecast error metrics (MAE, RMSE, MAPE, MASE)
Outputs written to reports/:
  baseline_evaluation.json
  residuals_plot.png
  backtest_forecast_plot.png
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from math import sqrt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
REPORTS = ROOT / 'reports'
MODELS = ROOT / 'models'
REPORTS.mkdir(exist_ok=True)

MODEL_PATH = MODELS / 'baseline_sarimax.pkl'
SERIES_PATH = DATA / 'monthly_global.csv'


def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def mase(y_true, y_pred, seasonality=12):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    if len(y_true) <= seasonality:
        return float('nan')
    diffs = np.abs(y_true[seasonality:] - y_true[:-seasonality])
    if len(diffs) == 0:
        return float('nan')
    d = diffs.mean()
    if d == 0:
        return float('nan')
    return float(np.mean(np.abs(y_true - y_pred)) / d)


def load_series():
    df = pd.read_csv(SERIES_PATH, parse_dates=['ds']).sort_values('ds')
    return df.set_index('ds')['y']


def residual_diagnostics(model, series):
    fitted = model.fittedvalues
    aligned = fitted.reindex(series.index)
    residuals = series - aligned
    fig, ax = plt.subplots(1, 2, figsize=(10,4))
    ax[0].plot(residuals.index, residuals.values)
    ax[0].set_title('Residuals over time')
    ax[1].hist(residuals.dropna(), bins=30, alpha=0.7)
    ax[1].set_title('Residual distribution')
    (REPORTS / 'residuals_plot.png').unlink(missing_ok=True)
    fig.tight_layout()
    fig.savefig(REPORTS / 'residuals_plot.png')
    return {
        'residual_mean': float(residuals.mean()),
        'residual_std': float(residuals.std()),
        'residual_abs_mean': float(residuals.abs().mean())
    }


def rolling_backtest(series, model_order_steps=12):
    # Use last 12 months as hold-out; perform expanding window forecasts 1-step ahead inside that horizon
    horizon = model_order_steps
    train = series.iloc[:-horizon]
    test = series.iloc[-horizon:]
    preds = []
    # Refit incremental for each test point (simpler for clarity; can optimize with update)
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    for i, (dt, actual) in enumerate(test.items()):
        sub_series = series.iloc[: len(train) + i]
        res = SARIMAX(sub_series, order=(1,1,1), seasonal_order=(0,1,1,12), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        # 1-step ahead forecast
        fcast = res.get_forecast(steps=1).predicted_mean.iloc[0]
        preds.append((dt, fcast, actual))
    preds_df = pd.DataFrame(preds, columns=['ds','forecast','actual']).set_index('ds')
    mae = mean_absolute_error(preds_df['actual'], preds_df['forecast'])
    rmse = sqrt(((preds_df['actual'] - preds_df['forecast'])**2).mean())
    bt_mape = mape(preds_df['actual'], preds_df['forecast'])
    bt_mase = mase(preds_df['actual'].values, preds_df['forecast'].values)

    # Benchmarks for the same horizon (1-step each point): naive (last observed), seasonal naive (t-12)
    naive_preds = []
    seasonal_naive_preds = []
    for i, (dt, actual) in enumerate(test.items()):
        context = series.iloc[: len(train) + i]
        naive_preds.append(context.iloc[-1])
        if len(context) > 12:
            seasonal_naive_preds.append(context.iloc[-12])
        else:
            seasonal_naive_preds.append(context.mean())
    naive_mae = mean_absolute_error(preds_df['actual'], naive_preds)
    seasonal_mae = mean_absolute_error(preds_df['actual'], seasonal_naive_preds)
    improvement_vs_naive = (1 - mae / naive_mae) if naive_mae else float('nan')
    improvement_vs_seasonal = (1 - mae / seasonal_mae) if seasonal_mae else float('nan')
    # Plot
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(series.index, series.values, label='actual (full)')
    ax.plot(preds_df.index, preds_df['forecast'], label='backtest 1-step forecasts')
    ax.legend(); ax.set_title('12-month rolling 1-step backtest')
    fig.tight_layout()
    fig.savefig(REPORTS / 'backtest_forecast_plot.png')
    return preds_df, {
        'mae': mae,
        'rmse': rmse,
        'mape': bt_mape,
        'mase': bt_mase,
        'naive_mae': naive_mae,
        'seasonal_naive_mae': seasonal_mae,
        'improvement_vs_naive': improvement_vs_naive,
        'improvement_vs_seasonal_naive': improvement_vs_seasonal
    }


def holdout_forecast(model, series, steps=12):
    # Out-of-sample multi-step forecast
    pred = model.get_forecast(steps=steps)
    idx = pd.date_range(start=series.index[-1] + pd.offsets.MonthBegin(1), periods=steps, freq='MS')
    f_mean = pred.predicted_mean
    conf = pred.conf_int()
    return pd.DataFrame({'forecast': f_mean.values, 'lower': conf.iloc[:,0].values, 'upper': conf.iloc[:,1].values}, index=idx)


def main():
    if not MODEL_PATH.exists():
        raise SystemExit('Baseline model missing; run train_baseline.py first.')
    series = load_series()
    model = joblib.load(MODEL_PATH)
    residual_stats = residual_diagnostics(model, series)
    backtest_df, backtest_metrics = rolling_backtest(series)
    holdout_df = holdout_forecast(model, series, steps=12)
    # Convert index keys to ISO strings for JSON safety
    bt_tail = {k.isoformat(): v for k, v in backtest_df.tail(3).to_dict(orient='index').items()}
    holdout_head = {k.isoformat(): v for k, v in holdout_df.head(3).to_dict(orient='index').items()}
    report = {
        'in_sample': residual_stats,
        'backtest_metrics': backtest_metrics,
        'backtest_last_rows': bt_tail,
        'holdout_forecast_head': holdout_head
    }
    (REPORTS / 'baseline_evaluation.json').write_text(json.dumps(report, indent=2, default=str))
    print('Evaluation complete. See reports/baseline_evaluation.json')


if __name__ == '__main__':
    main()
