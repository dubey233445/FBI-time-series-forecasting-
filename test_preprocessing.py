from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'


def test_global_monthly_exists():
    path = DATA_DIR / 'monthly_global.csv'
    assert path.exists(), 'monthly_global.csv missing (run preprocessing)'
    df = pd.read_csv(path)
    assert {'ds','y'}.issubset(df.columns)
    assert len(df) > 12


def test_processed_full_sample_columns():
    path = DATA_DIR / 'processed_full.csv'
    assert path.exists(), 'processed_full.csv missing'
    df = pd.read_csv(path, nrows=1000)
    for col in ['Latitude','Longitude','TYPE','month_start']:
        assert col in df.columns
