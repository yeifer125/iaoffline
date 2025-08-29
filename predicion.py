import requests
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from prophet import Prophet
from sklearn.metrics import mean_absolute_error
import os

st.set_page_config(page_title="By: cArbonAto", layout="wide")
st.title("📊 Posibles precios de CENADA - Predicción con Ranking")

# -------------------------------
# 📂 Crear carpetas
# -------------------------------
os.makedirs("models", exist_ok=True)

# -------------------------------
# 1️⃣ Descargar datos desde GitHub
# -------------------------------
url = "https://raw.githubusercontent.com/yeifer125/iadatos/main/historial.json"
response = requests.get(url)
data = response.json()
datos = pd.DataFrame(data)

# Convertir columnas numéricas
for col in ["minimo", "maximo", "moda", "promedio"]:
    datos[col] = pd.to_numeric(datos[col], errors="coerce")

# Convertir fechas
datos["fecha"] = pd.to_datetime(datos["fecha"], format="%d/%m/%Y", errors="coerce")

# Limpiar
historial = datos.dropna(subset=["fecha", "promedio"]).sort_values("fecha")

# -------------------------------
# 2️⃣ Selección de producto
# -------------------------------
if historial.empty:
    st.warning("No hay datos disponibles todavía.")
    st.stop()

productos = historial["producto"].unique()
producto = st.selectbox("Selecciona un producto", productos)

df_producto = historial[historial["producto"] == producto].copy()
df_producto.set_index("fecha", inplace=True)
df_producto = df_producto.sort_index()

if len(df_producto) < 10:
    st.warning("No hay suficientes datos para hacer predicción (mínimo 10 registros).")
    st.stop()

future_dates = pd.date_range(df_producto.index[-1] + pd.Timedelta(days=1), periods=10)

# -------------------------------
# 3️⃣ Ranking por backtesting
# -------------------------------
N = 5  # número de datos para validación
train = df_producto.iloc[:-N]
test = df_producto.iloc[-N:]

errors = {}

# --- ARIMA ---
try:
    model_arima = ARIMA(train["promedio"], order=(5,1,0))
    model_arima_fit = model_arima.fit()
    pred_arima_test = model_arima_fit.forecast(steps=N)
    errors["ARIMA"] = mean_absolute_error(test["promedio"], pred_arima_test)
    forecast_arima = model_arima_fit.forecast(steps=10)
except:
    errors["ARIMA"] = np.inf
    forecast_arima = [np.nan]*10

# --- Prophet ---
try:
    df_prophet_train = train.reset_index()[["fecha", "promedio"]]
    df_prophet_train.columns = ["ds", "y"]
    model_prophet = Prophet(daily_seasonality=True)
    model_prophet.fit(df_prophet_train)
    future = model_prophet.make_future_dataframe(periods=N)
    forecast_prophet = model_prophet.predict(future)
    pred_prophet_test = forecast_prophet.tail(N)["yhat"].values
    errors["Prophet"] = mean_absolute_error(test["promedio"], pred_prophet_test)

    # Predicciones futuras
    future = model_prophet.make_future_dataframe(periods=10)
    forecast_prophet = model_prophet.predict(future)
    forecast_prophet_vals = forecast_prophet.tail(10)["yhat"].values
except:
    errors["Prophet"] = np.inf
    forecast_prophet_vals = [np.nan]*10

# --- LSTM ---
forecast_lstm = [np.nan]*10
try:
    scaler = MinMaxScaler(feature_range=(0,1))
    precios_scaled = scaler.fit_transform(train["promedio"].values.reshape(-1,1))

    X, y = [], []
    window_size = 5
    for i in range(window_size, len(precios_scaled)):
        X.append(precios_scaled[i-window_size:i,0])
        y.append(precios_scaled[i,0])
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    def entrenar_lstm(X, y):
        model = Sequential()
        model.add(LSTM(50, input_shape=(X.shape[1],1)))
        model.add(Dense(1))
        model.compile(optimizer="adam", loss="mean_squared_error")
        early_stop = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
        model.fit(X, y, epochs=50, batch_size=1, verbose=0, callbacks=[early_stop])
        return model

    model_path = f"models/lstm_{producto}.keras"
    if os.path.exists(model_path):
        model_lstm = load_model(model_path)
    else:
        model_lstm = entrenar_lstm(X, y)
        model_lstm.save(model_path)

    # Validación con test
    lstm_input = precios_scaled[-window_size:].reshape(1, window_size, 1)
    preds_test = []
    for _ in range(N):
        pred = model_lstm.predict(lstm_input, verbose=0)
        preds_test.append(pred[0,0])
        lstm_input = np.append(lstm_input[:,1:,:], [[[pred[0][0]]]], axis=1)
    pred_lstm_test = scaler.inverse_transform(np.array(preds_test).reshape(-1,1)).flatten()
    errors["LSTM"] = mean_absolute_error(test["promedio"].values[:N], pred_lstm_test)

    # Predicciones futuras
    lstm_input = precios_scaled[-window_size:].reshape(1, window_size, 1)
    preds_future = []
    for _ in range(10):
        pred = model_lstm.predict(lstm_input, verbose=0)
        preds_future.append(pred[0,0])
        lstm_input = np.append(lstm_input[:,1:,:], [[[pred[0][0]]]], axis=1)
    forecast_lstm = scaler.inverse_transform(np.array(preds_future).reshape(-1,1)).flatten()
except:
    errors["LSTM"] = np.inf

# Ranking
ranking = sorted(errors.items(), key=lambda x: x[1])
mejor_modelo = ranking[0][0]

# -------------------------------
# 4️⃣ Visualización
# -------------------------------
plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(12,6))
ax.plot(df_producto.index, df_producto["promedio"], label="Histórico", color="#00ffcc", linewidth=2)
ax.plot(future_dates, forecast_arima, "--o", color="#ff4d4d", alpha=0.9, label="ARIMA")
ax.plot(future_dates, forecast_prophet_vals, "--o", color="#ffa500", alpha=0.9, label="Prophet")
ax.plot(future_dates, forecast_lstm, "--o", color="#66ff33", alpha=0.9, label="LSTM")

ax.set_title(f"Predicciones de {producto}", fontsize=16, color="white")
ax.set_xlabel("Fecha", color="white")
ax.set_ylabel("Precio", color="white")
ax.grid(True, alpha=0.3)
ax.legend()
fig.autofmt_xdate()
st.pyplot(fig)

# -------------------------------
# 5️⃣ Tabla comparativa
# -------------------------------
st.subheader("Últimos precios y predicciones")
tabla = pd.DataFrame({
    "Fecha": list(df_producto.index[-10:]) + list(future_dates),
    "Histórico": list(df_producto["promedio"].tail(10)) + [np.nan]*10,
    "ARIMA": [np.nan]*10 + list(forecast_arima),
    "Prophet": [np.nan]*10 + list(forecast_prophet_vals),
    "LSTM": [np.nan]*10 + list(forecast_lstm)
})

# Resaltar el mejor modelo
tabla_estilada = tabla.style.highlight_max(
    subset=["ARIMA","Prophet","LSTM"], axis=1, color="#00ffcc"
)

st.dataframe(tabla_estilada)
st.write(f"🏆 Modelo más preciso según validación: **{mejor_modelo}**")
