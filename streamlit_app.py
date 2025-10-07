import streamlit as st
from pathlib import Path
import pandas as pd
import json
import joblib
import folium
from streamlit_folium import st_folium
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
REPORTS_DIR = ROOT / 'reports'
MODELS_DIR = ROOT / 'models'


st.set_page_config(page_title='Crime Forecasting MVP', layout='wide')

st.title('Crime Forecasting — MVP')

# Load global series
global_csv = DATA_DIR / 'monthly_global.csv'
if not global_csv.exists():
    st.error(f'Missing {global_csv}. Run preprocessing first.')
    st.stop()

df_global = pd.read_csv(global_csv, parse_dates=['ds'])

# Load metrics
metrics = {}
metrics_path = REPORTS_DIR / 'metrics.json'
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text())

col1, col2 = st.columns([3,1])
with col1:
    st.subheader('Monthly crime counts (global)')
    st.line_chart(df_global.rename(columns={'ds':'index'}).set_index('index')['y'])
with col2:
    st.subheader('Forecast summary')
    if metrics:
        st.metric('MAE (in-sample)', f"{metrics.get('mae'):.1f}")
        st.metric('RMSE (in-sample)', f"{metrics.get('rmse'):.1f}")
    else:
        st.write('No metrics available')

st.markdown('---')

st.markdown('---')

# Add crime-type filter and dynamic re-aggregation
st.sidebar.header('Crime type filter')
proc_path = DATA_DIR / 'processed_full.csv'
if proc_path.exists():
    # load only necessary columns
    try:
        df_proc_all = pd.read_csv(proc_path, usecols=['month_start', 'TYPE', 'region'], parse_dates=['month_start'])
    except Exception:
        df_proc_all = pd.read_csv(proc_path, parse_dates=['month_start'])
    types = sorted(df_proc_all['TYPE'].dropna().unique())
else:
    df_proc_all = None
    types = []

selected_types = st.sidebar.multiselect('Crime types (empty = all)', options=types, default=[])

# region selector (move earlier so it's available to aggregation)
region = st.sidebar.selectbox('Region', options=['Global'] + sorted([p.stem.split('_')[-1] for p in (DATA_DIR / 'per_region').glob('monthly_region_*.csv')]))

st.markdown('---')

st.subheader('Dynamic forecast / filtered series')
model_path = MODELS_DIR / 'baseline_sarimax.pkl'
horizon = st.slider('Forecast horizon (months)', min_value=1, max_value=24, value=12)

def aggregate_filtered(df, region_sel, types_sel):
    df = df.copy()
    if types_sel:
        df = df[df['TYPE'].isin(types_sel)]
    if region_sel != 'Global':
        try:
            region_int = int(region_sel)
            df = df[df['region'] == region_int]
        except Exception:
            pass
    agg = df.groupby('month_start').size().reset_index(name='y')
    agg = agg.rename(columns={'month_start': 'ds'})
    agg = agg.sort_values('ds')
    return agg

agg_df = None
if df_proc_all is None:
    st.info('Processed full data missing; filtered aggregation unavailable. Run preprocessing to create `data/processed_full.csv`.')
else:
    agg_df = aggregate_filtered(df_proc_all, region, selected_types)
    st.write(f'Series length: {len(agg_df)} months')
    if len(agg_df) > 0:
        st.line_chart(agg_df.rename(columns={'ds':'index'}).set_index('index')['y'])

    # Forecast logic: use baseline model only for Global + no-type-filter (full series). Otherwise use seasonal-naive
    if st.button('Compute forecast'):
        # Priority: per-region model > global model > seasonal-naive
        per_region_model_path = MODELS_DIR / 'per_region' / f'model_region_{region}.pkl'
        if region != 'Global' and per_region_model_path.exists():
            try:
                res = joblib.load(per_region_model_path)
                pred = res.get_forecast(steps=horizon)
                pred_mean = pred.predicted_mean
                conf = pred.conf_int()
                last = pd.to_datetime(pd.read_csv(DATA_DIR / 'per_region' / f'monthly_region_{region}.csv', parse_dates=['ds'])['ds'].max())
                start = (last + pd.offsets.MonthBegin(1)).to_period('M').to_timestamp()
                idx = pd.date_range(start=start, periods=horizon, freq='MS')
                fig, ax = plt.subplots(figsize=(10,4))
                series = pd.read_csv(DATA_DIR / 'per_region' / f'monthly_region_{region}.csv', parse_dates=['ds']).set_index('ds')['y']
                ax.plot(series.index, series.values, label='actual')
                ax.plot(idx, pred_mean.values, label='region forecast')
                # conf may be shorter/structured differently, check shape
                try:
                    ax.fill_between(idx, conf.iloc[:,0].values, conf.iloc[:,1].values, color='gray', alpha=0.3, label='95% CI')
                except Exception:
                    pass
                ax.legend(); ax.set_title(f'Region {region} forecast next {horizon} months')
                st.pyplot(fig)
                # show per-region metrics if available
                prm = REPORTS_DIR / 'per_region_metrics.json'
                if prm.exists():
                    per_metrics = json.loads(prm.read_text())
                    if region in per_metrics:
                        rm = per_metrics[region]
                        st.write('Per-region metrics:')
                        st.write(rm)
            except Exception as e:
                st.error(f'Error using region model: {e}')
        elif model_path.exists() and (region == 'Global') and (not selected_types):
            try:
                res = joblib.load(model_path)
                pred = res.get_forecast(steps=horizon)
                pred_mean = pred.predicted_mean
                conf = pred.conf_int()
                last = pd.to_datetime(pd.read_csv(DATA_DIR / 'monthly_global.csv', parse_dates=['ds'])['ds'].max())
                start = (last + pd.offsets.MonthBegin(1)).to_period('M').to_timestamp()
                idx = pd.date_range(start=start, periods=horizon, freq='MS')
                fig, ax = plt.subplots(figsize=(10,4))
                # plot global actual
                series = pd.read_csv(DATA_DIR / 'monthly_global.csv', parse_dates=['ds']).set_index('ds')['y']
                ax.plot(series.index, series.values, label='actual')
                ax.plot(idx, pred_mean.values, label='forecast')
                ax.fill_between(idx, conf.iloc[:,0].values, conf.iloc[:,1].values, color='gray', alpha=0.3, label='95% CI')
                ax.legend(); ax.set_title(f'Forecast next {horizon} months')
                st.pyplot(fig)
            except Exception as e:
                st.error(f'Error using saved model: {e}')
        # Retrain option for selected region
        if region != 'Global' and df_proc_all is not None:
            if st.button('Retrain region model'):
                st.info(f'Retraining model for region {region} (this may take a moment)...')
                try:
                    # load region series
                    reg_csv = DATA_DIR / 'per_region' / f'monthly_region_{region}.csv'
                    df_reg = pd.read_csv(reg_csv, parse_dates=['ds'])
                    series = df_reg.set_index('ds')['y']
                    if len(series) < 24:
                        st.warning('Not enough data to train region model (need >=24 months).')
                    else:
                        from statsmodels.tsa.statespace.sarimax import SARIMAX
                        res = SARIMAX(series, order=(1,1,1), seasonal_order=(0,1,1,12), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                        out_path = MODELS_DIR / 'per_region' / f'model_region_{region}.pkl'
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        joblib.dump(res, out_path)
                        # update per-region metrics file
                        prm = REPORTS_DIR / 'per_region_metrics.json'
                        metrics = {}
                        if prm.exists():
                            metrics = json.loads(prm.read_text())
                        fitted = res.fittedvalues
                        mae = float(np.mean(np.abs(series.iloc[1:] - fitted.iloc[1:])))
                        rmse = float(np.sqrt(np.mean((series.iloc[1:] - fitted.iloc[1:])**2)))
                        metrics[region] = {'mae': mae, 'rmse': rmse}
                        prm.write_text(json.dumps(metrics, indent=2))
                        st.success('Region model retrained and saved.')
                except Exception as e:
                    st.error(f'Error retraining region model: {e}')
        else:
            # seasonal naive: compute average for each month-of-year and repeat
            if agg_df is None or len(agg_df) < 12:
                st.warning('Not enough data to compute seasonal-naive forecast (need >=12 months).')
            else:
                temp = agg_df.copy()
                temp['month'] = temp['ds'].dt.month
                monthly_avg = temp.groupby('month')['y'].mean()
                last = temp['ds'].max()
                start = (pd.to_datetime(last) + pd.offsets.MonthBegin(1)).to_period('M').to_timestamp()
                idx = pd.date_range(start=start, periods=horizon, freq='MS')
                preds = [monthly_avg.loc[d.month] if d.month in monthly_avg.index else monthly_avg.mean() for d in idx]
                fig, ax = plt.subplots(figsize=(10,4))
                ax.plot(temp['ds'], temp['y'], label='actual')
                ax.plot(idx, preds, label='seasonal-naive forecast')
                ax.legend(); ax.set_title(f'Seasonal-naive forecast next {horizon} months')
                st.pyplot(fig)

# region-specific display (handled earlier)

st.markdown('---')

st.subheader('Map of incidents (sample)')
processed = DATA_DIR / 'processed_full.csv'
if processed.exists():
    df_proc = pd.read_csv(processed, usecols=['Latitude','Longitude','TYPE'], nrows=5000)
    # create folium map
    m = folium.Map(location=[df_proc['Latitude'].mean(), df_proc['Longitude'].mean()], zoom_start=12)
    for _, r in df_proc.sample(min(500, len(df_proc))).iterrows():
        folium.CircleMarker(location=[r['Latitude'], r['Longitude']], radius=2, color='red', fill=True, fill_opacity=0.6)
    st_data = st_folium(m, width=700)
else:
    st.write('No processed data (run preprocessing)')

st.markdown('---')
st.write('Notes: This is a minimal demo. Use the sidebar to pick regions. Expand charts and interactive forecasts next.')
