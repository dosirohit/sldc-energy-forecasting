import streamlit as st
import pandas as pd
import numpy as np
import glob
import os
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="SLDC Wind & Solar Forecast", layout="wide")

st.title("⚡ SLDC Wind & Solar Generation Forecasting Dashboard")
st.markdown("Interactive machine learning model for grid load and renewable energy prediction.")

@st.cache_data
def load_and_train():
    folder_path = "Data"  # Looks in current directory
    excel_files = glob.glob(os.path.join(folder_path, "*.xlsx"))
    
    all_dfs = []
    for file in excel_files:
        try:
            xls = pd.ExcelFile(file)
            for sheet_name in xls.sheet_names:
                if sheet_name.lower().startswith('sheet'):
                    continue
                df_raw = pd.read_excel(xls, sheet_name=sheet_name, header=None)
                mask = df_raw.map(lambda x: str(x).strip().upper() == 'DATE') if hasattr(df_raw, 'map') else df_raw.applymap(lambda x: str(x).strip().upper() == 'DATE')
                coords = list(zip(*mask.values.nonzero()))
                if not coords:
                    continue
                r_idx, c_idx = coords[0]
                df_cropped = df_raw.iloc[r_idx:, c_idx:].reset_index(drop=True).T
                df_cropped.columns = df_cropped.iloc[0].astype(str).str.strip()
                df_clean = df_cropped[1:].reset_index(drop=True)
                df_clean = df_clean.loc[:, ~df_clean.columns.duplicated()]
                if 'DATE' in df_clean.columns:
                    df_clean['DATE'] = pd.to_datetime(df_clean['DATE'], errors='coerce')
                    df_clean = df_clean.dropna(subset=['DATE'])
                    if not df_clean.empty:
                        all_dfs.append(df_clean)
        except Exception:
            pass

    master_df = pd.concat(all_dfs, ignore_index=True).drop_duplicates(subset=['DATE']).sort_values('DATE').set_index('DATE')
    
    target_cols = ['Max Catered', 'Min Catered', 'WIND ENERGY', 'SOLAR ENERGY']
    for col in target_cols:
        master_df[col] = pd.to_numeric(master_df[col], errors='coerce')

    df_model = master_df[master_df['Max Catered'] < 50000].copy()
    df_model['Month'] = df_model.index.month
    df_model['DayOfWeek'] = df_model.index.dayofweek
    df_model['DayOfYear'] = df_model.index.dayofyear
    df_model['Max_Catered_Lag1'] = df_model['Max Catered'].shift(1)
    df_model['Min_Catered_Lag1'] = df_model['Min Catered'].shift(1)
    df_model['WIND_Lag1'] = df_model['WIND ENERGY'].shift(1)
    df_model['WIND_Roll7_Mean'] = df_model['WIND ENERGY'].rolling(7).mean()
    df_model['SOLAR_Lag1'] = df_model['SOLAR ENERGY'].shift(1)
    df_model['SOLAR_Roll7_Mean'] = df_model['SOLAR ENERGY'].rolling(7).mean()

    df_clean = df_model.dropna(subset=['WIND ENERGY', 'SOLAR ENERGY', 'WIND_Roll7_Mean']).copy()

    feature_cols = [
        'Max Catered', 'Min Catered', 'Month', 'DayOfWeek', 'DayOfYear',
        'Max_Catered_Lag1', 'Min_Catered_Lag1',
        'WIND_Lag1', 'WIND_Roll7_Mean',
        'SOLAR_Lag1', 'SOLAR_Roll7_Mean'
    ]

    X = df_clean[feature_cols]
    
    model_wind = RandomForestRegressor(n_estimators=100, random_state=42)
    model_wind.fit(X, df_clean['WIND ENERGY'])

    model_solar = RandomForestRegressor(n_estimators=100, random_state=42)
    model_solar.fit(X, df_clean['SOLAR ENERGY'])

    return model_wind, model_solar, df_clean

with st.spinner("Loading grid data and training models..."):
    model_wind, model_solar, df_clean = load_and_train()

st.sidebar.header("📊 Input Operational Parameters")

max_catered = st.sidebar.number_input("Max Catered (MW)", value=float(df_clean['Max Catered'].iloc[-1]))
min_catered = st.sidebar.number_input("Min Catered (MW)", value=float(df_clean['Min Catered'].iloc[-1]))
wind_lag = st.sidebar.number_input("Yesterday's Wind Generation (Mus)", value=float(df_clean['WIND ENERGY'].iloc[-1]))
solar_lag = st.sidebar.number_input("Yesterday's Solar Generation (Mus)", value=float(df_clean['SOLAR ENERGY'].iloc[-1]))

# Prepare live prediction input
latest_row = df_clean.iloc[-1].copy()
latest_row['Max Catered'] = max_catered
latest_row['Min Catered'] = min_catered
latest_row['WIND_Lag1'] = wind_lag
latest_row['SOLAR_Lag1'] = solar_lag

feature_cols = [
    'Max Catered', 'Min Catered', 'Month', 'DayOfWeek', 'DayOfYear',
    'Max_Catered_Lag1', 'Min_Catered_Lag1',
    'WIND_Lag1', 'WIND_Roll7_Mean',
    'SOLAR_Lag1', 'SOLAR_Roll7_Mean'
]

input_data = pd.DataFrame([latest_row[feature_cols]])

# Make Predictions
pred_w = model_wind.predict(input_data)[0]
pred_s = model_solar.predict(input_data)[0]
# Forecast Date
latest_date = df_clean.index.max()
forecast_date = latest_date + pd.Timedelta(days=1)
colA, colB = st.columns(2)

with colA:
    st.success(
        f"📊 Latest Data: {latest_date.strftime('%d-%b-%Y')}"
    )

with colB:
    st.info(
        f"🔮 Forecast For: {forecast_date.strftime('%d-%b-%Y')}"
    )

col1, col2 = st.columns(2)
with col1:
    st.metric("🌀 Predicted Wind Energy", f"{pred_w:.2f} Mus")
with col2:
    st.metric("☀️ Predicted Solar Energy", f"{pred_s:.2f} Mus")

st.subheader("📈 Historical Data Overview")
st.line_chart(df_clean[['WIND ENERGY', 'SOLAR ENERGY']].tail(60))