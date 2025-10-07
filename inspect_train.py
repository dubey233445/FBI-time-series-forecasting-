import pandas as pd
import numpy as np
from pathlib import Path

path = Path(r"c:\Users\priyanshu\Desktop\Skill\Train.xlsx")
print('Reading', path)
try:
    df = pd.read_excel(path)
except Exception as e:
    print('ERROR reading Excel:', e)
    raise SystemExit(1)

print('\nShape:', df.shape)
print('\nColumn dtypes:')
print(df.dtypes)

print('\nFirst 10 rows:')
with pd.option_context('display.max_columns', None):
    print(df.head(10).to_string(index=False))

print('\nMissing values per column:')
print(df.isna().sum())

# Heuristics for date column
date_candidates = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower() or 'timestamp' in c.lower()]
print('\nDate/time column candidates:', date_candidates)

parsed_dates = []
for c in df.columns:
    try:
        ser = pd.to_datetime(df[c], errors='coerce')
        non_null = ser.notna().sum()
        if non_null > 0 and non_null >= 0.5 * len(df):
            parsed_dates.append((c, non_null))
    except Exception:
        pass
print('Auto-parsed date-like columns (name, non-null count):', parsed_dates)

# Look for lat/lon
lat_candidates = [c for c in df.columns if 'lat' in c.lower()]
lon_candidates = [c for c in df.columns if 'lon' in c.lower() or 'lng' in c.lower()]
print('\nLatitude candidates:', lat_candidates)
print('Longitude candidates:', lon_candidates)

# Show unique values for crime type-like columns
crime_candidates = [c for c in df.columns if 'crime' in c.lower() or 'offense' in c.lower() or 'type' in c.lower()]
print('\nCrime-type column candidates:', crime_candidates)
for c in crime_candidates[:3]:
    print(f'Unique values in {c}:', df[c].dropna().unique()[:20])

# Quick geographic sanity check
if lat_candidates and lon_candidates:
    lat = df[lat_candidates[0]]
    lon = df[lon_candidates[0]]
    print('\nGeographic sample (non-null rows):')
    geo = df[[lat_candidates[0], lon_candidates[0]]].dropna().head(10)
    print(geo.to_string(index=False))

print('\nValue counts for first 5 columns:')
for c in df.columns[:5]:
    print(f'-- {c} --')
    print(df[c].value_counts(dropna=False).head(10))

print('\nDone')
