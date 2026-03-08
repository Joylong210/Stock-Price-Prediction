pip install pandas numpy matplotlib statsmodels yfinance
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import statsmodels.api as sm

# 1. Download NVDA Data
# We download from 2019 to the end of 2025
ticker = "NVDA"
data = yf.download(ticker, start="2019-01-01", end="2025-12-31")

# We use 'Close' prices for forecasting
series = data['Close']

# 2. Split into Training and Testing sets
# Training: Jan 2019 - Dec 2024
# Testing: Jan 2025 - Dec 2025
train = series[:'2024-12-31']
test = series['2025-01-01':]

print(f"Training samples: {len(train)}")
print(f"Testing samples: {len(test)}")

# 3. Fit ARIMA Model
# Note: In a real scenario, you'd use ACF/PACF plots or auto_arima to find (p, d, q).
# For stock data, a common starting point is (5, 1, 0) or (1, 1, 1).
# We'll use (5, 1, 0) here as a robust baseline for daily data.
model = ARIMA(train, order=(5, 1, 0))
model_fit = model.fit()

# 4. Diagnostic Plots
# Statsmodels provides a convenient function that plots exactly what you asked for:
# Standardized residuals, Histogram + Density, QQ-plot, and Correlogram.
fig = model_fit.plot_diagnostics(figsize=(12, 10))
plt.suptitle(f"ARIMA Diagnostics for {ticker}", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# 5. Forecasting the Test Set (2025)
forecast_steps = len(test)
forecast_result = model_fit.get_forecast(steps=forecast_steps)
forecast_mean = forecast_result.predicted_mean
conf_int = forecast_result.conf_int()

# 6. Plotting the Results
plt.figure(figsize=(12, 6))
plt.plot(train.index[-200:], train.tail(200), label='Training Data (Recent)')
plt.plot(test.index, test, label='Actual 2025 Data', color='gray', alpha=0.5)
plt.plot(test.index, forecast_mean, label='ARIMA Forecast', color='red')
plt.fill_between(test.index, conf_int.iloc[:, 0], conf_int.iloc[:, 1], color='pink', alpha=0.3)
plt.title(f"{ticker} Stock Price Forecast for 2025")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(True)
plt.show()

# Summary of the model
print(model_fit.summary())