import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

st.title("Sales Forecasting System (ARIMA)")

# Load data
df = pd.read_csv("sales_data.csv")
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Train-Test split
train = df.iloc[:14]
test = df.iloc[14:]

# ARIMA Model
model = ARIMA(train['Sales'], order=(1,1,1))
model_fit = model.fit()

forecast = model_fit.forecast(steps=len(test))

# Metrics
rmse = np.sqrt(mean_squared_error(test['Sales'], forecast))
mape = np.mean(np.abs((test['Sales'] - forecast) / test['Sales'])) * 100

st.write("### Evaluation Metrics")
st.write("RMSE:", rmse)
st.write("MAPE:", mape)

# Plot
fig, ax = plt.subplots()
ax.plot(train.index, train['Sales'], label="Train")
ax.plot(test.index, test['Sales'], label="Actual")
ax.plot(test.index, forecast, label="Predicted")
ax.legend()

st.pyplot(fig)
