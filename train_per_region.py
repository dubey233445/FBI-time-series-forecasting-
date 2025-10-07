"""Train SARIMAX models per region using the CSVs in data/per_region.
Saves models to models/per_region/ and metrics to reports/per_region_metrics.json
"""
from pathlib import Path
import pandas as pd
import json
import joblib
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data' / 'per_region'
MODELS_DIR = ROOT / 'models' / 'per_region'
REPORTS_DIR = ROOT / 'reports'

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def train_on_file(path: Path):
    df = pd.read_csv(path, parse_dates=['ds'])
    df = df.sort_values('ds')
    series = df.set_index('ds')['y']
    if len(series) < 36:
        return None
    try:
        res = SARIMAX(series, order=(1,1,1), seasonal_order=(0,1,1,12), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        fitted = res.fittedvalues
        mae = float(mean_absolute_error(series.iloc[1:], fitted.iloc[1:]))
        rmse = float(np.sqrt(np.mean((series.iloc[1:] - fitted.iloc[1:])**2)))
        return {'model': res, 'mae': mae, 'rmse': rmse}
    except Exception as e:
        print('Error training', path, e)
        return None


def main():
    results = {}
    for f in sorted(DATA_DIR.glob('monthly_region_*.csv')):
        region = f.stem.split('_')[-1]
        print('Training region', region)
        out = train_on_file(f)
        if out is None:
            print('  skipped (not enough data or error)')
            continue
        # save model
        joblib.dump(out['model'], MODELS_DIR / f'model_region_{region}.pkl')
        results[region] = {'mae': out['mae'], 'rmse': out['rmse']}
    (REPORTS_DIR / 'per_region_metrics.json').write_text(json.dumps(results, indent=2))
    print('Done. Models saved to', MODELS_DIR)


if __name__ == '__main__':
    main()
