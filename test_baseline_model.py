from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / 'models'
DATA_DIR = ROOT / 'data'


def test_baseline_model_forecast():
    model_path = MODELS_DIR / 'baseline_sarimax.pkl'
    if not model_path.exists():
        import pytest
        pytest.skip('Baseline model not trained')
    res = joblib.load(model_path)
    series = pd.read_csv(DATA_DIR / 'monthly_global.csv', parse_dates=['ds']).set_index('ds')['y']
    fc = res.get_forecast(steps=3)
    assert len(fc.predicted_mean) == 3
