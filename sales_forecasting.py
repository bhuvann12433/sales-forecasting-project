import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# -------------------------
# 1. Load Dataset
# -------------------------
df = pd.read_csv("sales_data.csv")

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# -------------------------
# 2. Train-Test Split (Time Based)
# -------------------------
train = df.iloc[:14]   # First 14 months for training
test = df.iloc[14:]    # Remaining for testing

# -------------------------
# 3. Apply ARIMA Model
# -------------------------
model = ARIMA(train['Sales'], order=(1,1,1))
model_fit = model.fit()

# Forecast
forecast = model_fit.forecast(steps=len(test))

# -------------------------
# 4. Evaluation
# -------------------------

# RMSE
rmse = np.sqrt(mean_squared_error(test['Sales'], forecast))

# MAPE
mape = np.mean(np.abs((test['Sales'] - forecast) / test['Sales'])) * 100

print("RMSE:", rmse)
print("MAPE:", mape)

# -------------------------
# 5. Plot Results
# -------------------------
plt.figure(figsize=(8,5))
plt.plot(train.index, train['Sales'], label="Train")
plt.plot(test.index, test['Sales'], label="Actual")
plt.plot(test.index, forecast, label="Predicted")
plt.legend()
plt.title("Sales Forecasting using ARIMA")
plt.show()
