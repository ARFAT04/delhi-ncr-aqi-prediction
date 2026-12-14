
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from tensorflow import keras

st.set_page_config(
    page_title="Delhi NCR AQI Intelligence",
    page_icon="🌫️",
    layout="wide"
)

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "delhi_ncr_aqi_dataset.csv"
MODEL_PATH = ROOT / "models" / "cnn_lstm_final_model.keras"
SCALER_PATH = ROOT / "models" / "preprocessor_scaler.joblib"

FEATURE_COLS = [
    'pm25', 'pm10', 'no2', 'so2', 'co', 'o3',
    'temperature', 'humidity', 'wind_speed', 'visibility',
    'latitude', 'longitude', 'city_enc', 'station_enc',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos',
    'dow_sin', 'dow_cos', 'is_weekend', 'season_enc',
    'aqi_lag_1', 'aqi_lag_2', 'aqi_lag_4', 'aqi_lag_8',
    'aqi_lag_24', 'aqi_roll_mean_24h', 'aqi_roll_std_24h',
    'aqi_roll_mean_7d', 'aqi_roll_std_7d',
    'aqi_roll_mean_30d', 'aqi_roll_std_30d',
    'pm25_x_humidity', 'windspeed_x_no2', 'pm_ratio',
    'ventilation_idx', 'is_covid_lockdown', 'is_diwali_window'
]


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["datetime"])
    return df.sort_values(
        ["station", "datetime"]
    ).reset_index(drop=True)


@st.cache_resource
def load_artifacts():
    model = keras.models.load_model(
        MODEL_PATH,
        compile=False
    )
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def add_features(raw):
    df = raw.copy().sort_values(
        ["station", "datetime"]
    ).reset_index(drop=True)

    grouped = df.groupby("station", sort=False)

    df["aqi_lag_1"] = grouped["aqi"].shift(1)
    df["aqi_lag_2"] = grouped["aqi"].shift(2)
    df["aqi_lag_4"] = grouped["aqi"].shift(4)
    df["aqi_lag_8"] = grouped["aqi"].shift(8)
    df["aqi_lag_24"] = grouped["aqi"].shift(24)

    for name, window in [
        ("24h", 4),
        ("7d", 28),
        ("30d", 120)
    ]:
        df[f"aqi_roll_mean_{name}"] = grouped["aqi"].transform(
            lambda s: s.shift(1).rolling(
                window, min_periods=1
            ).mean()
        )

        df[f"aqi_roll_std_{name}"] = grouped["aqi"].transform(
            lambda s: s.shift(1).rolling(
                window, min_periods=1
            ).std()
        ).fillna(0.0)

    df["pm25_x_humidity"] = (
        df["pm25"] * (df["humidity"] / 100.0)
    )

    df["windspeed_x_no2"] = (
        df["wind_speed"] * df["no2"]
    )

    df["pm_ratio"] = (
        df["pm25"] / (df["pm10"] + 1e-5)
    )

    df["ventilation_idx"] = (
        df["wind_speed"] * df["visibility"] * 10.0
    )

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"].astype(float) / 24.0
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"].astype(float) / 24.0
    )

    df["month_sin"] = np.sin(
        2 * np.pi * (df["month"].astype(float) - 1) / 12.0
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (df["month"].astype(float) - 1) / 12.0
    )

    dow_map = {
        "Monday": 0,
        "Tuesday": 1,
        "Wednesday": 2,
        "Thursday": 3,
        "Friday": 4,
        "Saturday": 5,
        "Sunday": 6
    }

    if pd.api.types.is_numeric_dtype(df["day_of_week"]):
        dow = df["day_of_week"].astype(float)
    else:
        dow = (
            df["day_of_week"]
            .astype(str)
            .map(dow_map)
            .fillna(0)
            .astype(float)
        )

    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    season_map = {
        "winter": 0,
        "summer": 1,
        "monsoon": 2,
        "post_monsoon": 3
    }

    if pd.api.types.is_numeric_dtype(df["season"]):
        df["season_enc"] = df["season"].astype(int)
    else:
        df["season_enc"] = (
            df["season"]
            .astype(str)
            .str.lower()
            .map(season_map)
            .fillna(0)
            .astype(int)
        )

    # Match the LabelEncoder ordering used in the notebook.
    city_classes = sorted(df["city"].astype(str).unique())
    station_classes = sorted(df["station"].astype(str).unique())

    city_map = {
        value: index
        for index, value in enumerate(city_classes)
    }

    station_map = {
        value: index
        for index, value in enumerate(station_classes)
    }

    df["city_enc"] = df["city"].astype(str).map(city_map)
    df["station_enc"] = df["station"].astype(str).map(station_map)

    dt = df["datetime"]

    c1 = (
        (dt >= "2020-03-25") &
        (dt <= "2020-05-31 23:59:59")
    )

    c2 = (
        (dt >= "2021-04-19") &
        (dt <= "2021-05-30 23:59:59")
    )

    df["is_covid_lockdown"] = (c1 | c2).astype(int)

    diwali_ranges = [
        ("2020-11-11", "2020-11-17 23:59:59"),
        ("2021-11-01", "2021-11-07 23:59:59"),
        ("2022-10-21", "2022-10-27 23:59:59"),
        ("2023-11-09", "2023-11-15 23:59:59"),
        ("2024-10-29", "2024-11-04 23:59:59"),
        ("2025-10-17", "2025-10-23 23:59:59")
    ]

    mask = pd.Series(False, index=df.index)

    for start, end in diwali_ranges:
        mask |= (dt >= start) & (dt <= end)

    df["is_diwali_window"] = mask.astype(int)

    return df


def aqi_category(value):
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Satisfactory"
    if value <= 200:
        return "Moderate"
    if value <= 300:
        return "Poor"
    if value <= 400:
        return "Very Poor"
    return "Severe"


# --------------------------------------------------
# APPLICATION
# --------------------------------------------------

st.title("🌫️ Delhi NCR Air Quality Intelligence")

st.caption(
    "Historical air-quality analysis and 24-hour-ahead "
    "AQI forecasting using the trained CNN-LSTM model."
)

try:
    raw = load_data()
    model, scaler = load_artifacts()

except Exception as exc:
    st.error(
        f"Could not load project data or model: {exc}"
    )

    st.info(
        "Check that the model archive is a valid Keras "
        "archive and that all required files are committed to GitHub."
    )

    st.stop()


# --------------------------------------------------
# CITY AND STATION SELECTION
# --------------------------------------------------

cities = sorted(
    raw["city"].dropna().astype(str).unique()
)

city = st.sidebar.selectbox(
    "Select city",
    cities
)

city_df = raw[
    raw["city"].astype(str) == city
]

stations = sorted(
    city_df["station"].dropna().astype(str).unique()
)

station = st.sidebar.selectbox(
    "Select monitoring station",
    stations
)

station_raw = city_df[
    city_df["station"].astype(str) == station
].sort_values("datetime")


# --------------------------------------------------
# LATEST AQI METRICS
# --------------------------------------------------

latest = station_raw.iloc[-1]

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Latest recorded AQI",
    f"{latest['aqi']:.0f}",
    aqi_category(float(latest["aqi"]))
)

m2.metric(
    "PM2.5",
    f"{latest['pm25']:.1f} µg/m³"
)

m3.metric(
    "PM10",
    f"{latest['pm10']:.1f} µg/m³"
)

m4.metric(
    "Observations",
    f"{len(station_raw):,}"
)


# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "📊 Historical analysis",
    "🧠 24-hour prediction",
    "ℹ️ About the model"
])


# --------------------------------------------------
# TAB 1: HISTORICAL ANALYSIS
# --------------------------------------------------

with tab1:

    st.subheader(f"Historical AQI — {station}")

    # Explicit datetime X-axis and AQI Y-axis.
    chart_df = station_raw[
        ["datetime", "aqi"]
    ].tail(500).copy()

    chart_df["datetime"] = pd.to_datetime(
        chart_df["datetime"]
    )

    chart_df["aqi"] = pd.to_numeric(
        chart_df["aqi"],
        errors="coerce"
    )

    chart_df = chart_df.dropna()

    st.line_chart(
        chart_df,
        x="datetime",
        y="aqi"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Pollutant concentrations")

        pollutant_df = station_raw[
            [
                "datetime",
                "pm25",
                "pm10",
                "no2",
                "so2",
                "o3"
            ]
        ].tail(300).copy()

        pollutant_df["datetime"] = pd.to_datetime(
            pollutant_df["datetime"]
        )

        pollutant_columns = [
            "pm25",
            "pm10",
            "no2",
            "so2",
            "o3"
        ]

        for column in pollutant_columns:
            pollutant_df[column] = pd.to_numeric(
                pollutant_df[column],
                errors="coerce"
            )

        pollutant_df = pollutant_df.dropna()

        st.line_chart(
            pollutant_df,
            x="datetime",
            y=pollutant_columns
        )

    with right:

        st.subheader("City-wise average AQI")

        city_avg = (
            raw.groupby("city", as_index=False)["aqi"]
            .mean()
            .sort_values("aqi", ascending=False)
        )

        st.bar_chart(
            city_avg,
            x="city",
            y="aqi"
        )


# --------------------------------------------------
# TAB 2: 24-HOUR AQI PREDICTION
# --------------------------------------------------

with tab2:

    st.subheader("CNN-LSTM forecast")

    st.write(
        "The model uses the latest 16 observations for "
        "the selected station and forecasts AQI 24 hours ahead."
    )

    engineered = add_features(raw)

    station_features = engineered[
        (engineered["station"].astype(str) == station) &
        (engineered["city"].astype(str) == city)
    ].sort_values("datetime")

    valid = station_features.dropna(
        subset=FEATURE_COLS
    )

    if len(valid) < 16:

        st.warning(
            "Not enough valid historical observations "
            "to create a 16-step input sequence."
        )

    else:

        sequence = (
            valid[FEATURE_COLS]
            .tail(16)
            .astype(float)
        )

        scaled = scaler.transform(sequence)

        x = np.asarray(
            scaled,
            dtype=np.float32
        ).reshape(
            1,
            16,
            len(FEATURE_COLS)
        )

        prediction = float(
            model.predict(x, verbose=0).reshape(-1)[0]
        )

        prediction = max(
            0.0,
            min(500.0, prediction)
        )

        st.metric(
            "Predicted AQI (24 hours ahead)",
            f"{prediction:.1f}",
            aqi_category(prediction)
        )

        st.caption(
            f"Latest input observation: "
            f"{valid.iloc[-1]['datetime']}"
        )

        st.info(
            "This is a model forecast based on historical patterns, "
            "not a live CPCB reading. AQI values in the source "
            "dataset are capped at 500."
        )


# --------------------------------------------------
# TAB 3: MODEL INFORMATION
# --------------------------------------------------

with tab3:

    st.subheader("Model and methodology")

    st.markdown("""
    - **Architecture:** Conv1D → MaxPooling1D → LSTM → Dropout → Dense.
    - **Input:** 16 time steps × 39 engineered features.
    - **Forecast horizon:** 24 hours (four observations ahead at the
      dataset's four-observations-per-day cadence).
    - **Preprocessing:** StandardScaler fitted on the 2020–2023
      training period.
    - **Evaluation:** Chronological split — training 2020–2023,
      validation 2024, test 2025.

    Feature attributions and counterfactual simulations from the
    research notebook are statistical model explanations, not
    proof of physical causality.
    """)

    st.write("Selected station:", station)

    st.write(
        "Dataset date range:",
        raw["datetime"].min(),
        "to",
        raw["datetime"].max()
    )
