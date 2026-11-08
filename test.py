import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt


# Sample historical observations

df = pd.DataFrame({
    "ds": pd.date_range("2024-01-01", periods=60),
    "y": [100 + i * 2 + (i % 7) * 3 for i in range(60)]
})

# Initialize and train forecasting model

model = Prophet()
model.fit(df)

# Generate a 30-day forecast

future = model.make_future_dataframe(periods=1000)
forecast = model.predict(future)

# Display predictions

print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(10))

# Plot forecast

model.plot(forecast)
plt.title("Forecasted Values")
plt.xlabel("Date")
plt.ylabel("Predicted Value")
plt.show()
