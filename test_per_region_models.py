from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / 'models' / 'per_region'
DATA_DIR = ROOT / 'data' / 'per_region'


def test_any_region_model_loads():
    models = list(MODELS_DIR.glob('model_region_*.pkl'))
    if not models:
        import pytest
        pytest.skip('No region models trained')
    # pick one
    mpath = models[0]
    res = joblib.load(mpath)
    # ensure we can forecast
    region = mpath.stem.split('_')[-1]
    csv = DATA_DIR / f'monthly_region_{region}.csv'
    if not csv.exists():
        import pytest
        pytest.skip('Region csv missing')
    df = pd.read_csv(csv, parse_dates=['ds']).set_index('ds')['y']
    fc = res.get_forecast(steps=2)
    assert len(fc.predicted_mean) == 2
