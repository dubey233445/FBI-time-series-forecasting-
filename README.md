Crime Forecasting MVP
=====================

An end-to-end minimal product to ingest historical incident-level crime data, engineer features, cluster spatial locations, train baseline (global + per-region) time‑series models, and surface interactive forecasts in a Streamlit dashboard.

Features
--------
* Preprocessing pipeline (`src/preprocessing.py`):
  * Date parsing, temporal features, coordinate cleaning, KMeans spatial clustering.
  * Monthly aggregation (global + per-region).
* Baseline SARIMAX global model (`models/train_baseline.py`).
* Per-region SARIMAX models (`models/train_per_region.py`).
* Dashboard (`dashboard/streamlit_app.py`):
  * Global & per-region series visualization.
  * Dynamic forecast (global, per-region, or seasonal-naive fallback).
  * Crime-type filtering & on-the-fly re-aggregation.
  * Folium map sample of recent incidents.
  * Region model retraining button (in-app) for rapid iteration.

Directory Structure (key parts)
-------------------------------
```
src/
  preprocessing.py            # Data pipeline
models/
  train_baseline.py           # Global SARIMAX trainer
  train_per_region.py         # Per-region trainers
  baseline_sarimax.pkl        # Trained global model
  per_region/model_region_X.pkl
data/
  monthly_global.csv          # (ds,y) global monthly counts
  per_region/monthly_region_X.csv
  processed_full.csv          # Full processed dataset
dashboard/
  streamlit_app.py            # Streamlit UI
reports/
  metrics.json                # Global model metrics
  per_region_metrics.json     # Per-region metrics
tests/
  test_preprocessing.py
  test_baseline_model.py
  test_per_region_models.py
```

Quick Start
-----------
1. Activate virtual environment (already present as `vnb`):
   ```powershell
   & C:/Users/priyanshu/Desktop/Skill/vnb/Scripts/Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   C:/Users/priyanshu/Desktop/Skill/vnb/Scripts/python.exe -m pip install -r requirements.txt
   ```
3. Run preprocessing pipeline:
   ```powershell
   C:/Users/priyanshu/Desktop/Skill/vnb/Scripts/python.exe src/preprocessing.py
   ```
4. Train global baseline (optional if already present):
   ```powershell
   C:/Users/priyanshu/Desktop/Skill/vnb/Scripts/python.exe models/train_baseline.py
   ```
5. Train per-region models:
   ```powershell
   C:/Users/priyanshu/Desktop/Skill/vnb/Scripts/python.exe models/train_per_region.py
   ```
6. Launch dashboard:
   ```powershell
   C:/Users/priyanshu/Desktop/Skill/vnb/Scripts/python.exe -m streamlit run dashboard/streamlit_app.py
   ```

Running Tests
-------------
```
C:/Users/priyanshu/Desktop/Skill/vnb/Scripts/python.exe -m pytest -q
```
Tests included:
* `test_preprocessing.py` – validates core output files & columns.
* `test_baseline_model.py` – forecasts 3 steps with global model.
* `test_per_region_models.py` – loads one region model and forecasts.

Deployment (Streamlit Cloud / Container)
---------------------------------------
1. Pin versions (optional but recommended) – copy current resolved versions:
   ```powershell
   C:/Users/priyanshu/Desktop/Skill/vnb/Scripts/python.exe -m pip freeze > requirements.txt
   ```
2. Push repo to GitHub.
3. Streamlit Cloud: Create new app, point to `dashboard/streamlit_app.py`, Python 3.12 runtime.
4. (Container) Minimal `Dockerfile` example:
   ```Dockerfile
   FROM python:3.12-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install --no-cache-dir -r requirements.txt
   COPY . .
   EXPOSE 8501
   CMD ["streamlit", "run", "dashboard/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
   ```

Forecast Modes Logic
--------------------
* Per-region selected & model exists → region SARIMAX forecast.
* Global + no filters → global SARIMAX forecast.
* Any filters (crime types) or missing model → seasonal-naive fallback.

Retraining Region Models In-App
-------------------------------
Use the "Retrain region model" button after selecting a region. The model & metrics files will be overwritten with the updated fit.

Roadmap / Future Enhancements
-----------------------------
* LSTM or Temporal Fusion Transformer weekly forecast layer.
* Model performance dashboard (rolling out-of-sample evaluation).
* Geospatial smoothing (H3 / GeoHash) instead of raw KMeans.
* Anomaly detection (spikes vs expected baseline).
* Alerting & export (email/webhook) for threshold breaches.

Troubleshooting
---------------
* Missing files: Re-run preprocessing; verify `Train.xlsx` exists at project root.
* Slow SARIMAX training: Reduce seasonal order or difference less; or switch to a faster model (e.g., exponential smoothing) for large-scale deployment.
* Memory constraints: Limit sample size in the Folium map (already capped to 500 points).

License
-------
MVP educational / internal use. Add a formal license before external distribution.

