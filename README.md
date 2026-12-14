# Delhi NCR Air Quality Intelligence

A Streamlit dashboard for historical Delhi NCR air-quality analysis and 24-hour-ahead AQI forecasting with a trained CNN-LSTM model.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push this repository to GitHub, then create an app at https://share.streamlit.io/ using `app.py` as the main file.

## Files
- `app.py`: Streamlit application
- `data/delhi_ncr_aqi_dataset.csv`: source dataset
- `models/cnn_lstm_final_model.keras`: supplied Keras model archive
- `models/preprocessor_scaler.joblib`: fitted preprocessing scaler

The forecasting tab reconstructs the 39 features and feeds the latest 16 observations for a station to the model. The forecast is a model estimate, not a live CPCB reading.
