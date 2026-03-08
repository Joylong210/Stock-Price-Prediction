import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load NVDA Data
ticker = "NVDA"
data = yf.download(ticker, start="2019-01-01", end="2024-12-31")

# 2. Extract the 'Close' column safely
# If yfinance returns a MultiIndex (e.g., ['Close', 'NVDA']), this selects just the values
if isinstance(data.columns, pd.MultiIndex):
    prices = data['Close'][ticker].ffill()
else:
    prices = data['Close'].ffill()

# 3. Calculate Daily Log Returns
log_returns = np.log(prices / prices.shift(1)).dropna()

# --- THE FIX: FORCE TO FLOAT ---
# We use .mean() and .std(), then cast to float to strip away Pandas indexing
u = float(log_returns.mean())
var = float(log_returns.var())
stdev = float(log_returns.std())
drift = u - (0.5 * var)

last_price = float(prices.iloc[-1])

print(f"Starting Price: ${last_price:.2f}")
print(f"Daily Drift: {drift:.6f}")
print(f"Daily Volatility: {stdev:.6f}")

# 4. Simulation Settings
t_intervals = 252  # Trading days in 2025
iterations = 1000  # Number of paths

# 5. Generate Random Daily Returns using NumPy (Pure math, no Pandas alignment)
# np.random.standard_normal creates the 'shocks' (Z)
Z = np.random.standard_normal((t_intervals, iterations))
daily_returns = np.exp(drift + stdev * Z)

# 6. Create Price Paths
# Create an array of the same shape as daily_returns
price_paths = np.zeros_like(daily_returns)
price_paths[0] = last_price # Set day 1 to the last price of 2024

# Loop through days to compound the returns
for t in range(1, t_intervals):
    price_paths[t] = price_paths[t - 1] * daily_returns[t]

# Convert to DataFrame for plotting
simulation_df = pd.DataFrame(price_paths)

# 7. Visualization
plt.figure(figsize=(12, 7))
plt.plot(simulation_df, color='green', alpha=0.02) # Faint green paths
plt.plot(simulation_df.mean(axis=1), color='black', linewidth=3, label='Expected Mean Path')

# Add Confidence Intervals
plt.plot(simulation_df.quantile(0.95, axis=1), color='blue', linestyle='--', label='Bull Case (Top 5%)')
plt.plot(simulation_df.quantile(0.05, axis=1), color='red', linestyle='--', label='Bear Case (Bottom 5%)')

plt.title(f"NVDA 2025 Monte Carlo Forecast (1,000 Simulations)", fontsize=14)
plt.xlabel("Days into 2025")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# 8. Summary Statistics
final_prices = simulation_df.iloc[-1]
print(f"\n--- 2025 NVDA Forecast Summary ---")
print(f"Average Forecasted Price: ${final_prices.mean():.2f}")
print(f"95% Confidence (Bull):   ${final_prices.quantile(0.95):.2f}")
print(f"5% Confidence (Bear):    ${final_prices.quantile(0.05):.2f}")
print(f"Probability of Growth:   {(final_prices > last_price).mean()*100:.1f}%")