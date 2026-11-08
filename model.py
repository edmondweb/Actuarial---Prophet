import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet


# GENERATE HISTORICAL INSURANCE CLAIMS

np.random.seed(42)

# Five years of monthly data

dates = pd.date_range(
    start="2021-01-01",
    periods=60,
    freq="MS"
)

# Simulate claims with trend and seasonality

time = np.arange(60)

trend = 100 + 1.5 * time

seasonality = 20 * np.sin(
    2 * np.pi * time / 12
)

expected_claims = trend + seasonality

# Claims are counts, so use a Poisson distribution

claims = np.random.poisson(expected_claims)

df = pd.DataFrame({
    "ds": dates,
    "y": claims
})

print("\nHistorical Insurance Claims Data")
print(df.head())

# 2. SPLIT TRAINING AND TESTING DATA

train = df.iloc[:-12].copy()
test = df.iloc[-12:].copy()


# 3. TRAIN THE PROPHET MODEL

model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False,
    interval_width=0.95
)

model.fit(train)

# 4. PREDICT THE TEST PERIOD

future_test = model.make_future_dataframe(
    periods=12,
    freq="MS"
)

predictions = model.predict(future_test)

test_forecast = predictions[
    predictions["ds"].isin(test["ds"])
].copy()


# 5. EVALUATE MODEL ACCURACY

actual = test["y"].to_numpy()
predicted = test_forecast["yhat"].to_numpy()

nae = np.mean(np.abs(actual - predicted))

rmse = np.sqrt(
    np.mean((actual - predicted) ** 2)
)

print("\nMODEL PERFORMANCE METRICS")
print(f"MAE: {nae:.2f} claims")
print(f"RMSE: {rmse:.2f} claims")


# 6. REFIT MODEL ON ALL HISTORICAL DATA

final_model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False,
    interval_width=0.95
)

final_model.fit(df)

# Forecast for the next 12 Months

future = final_model.make_future_dataframe(
    periods=12,
    freq="MS"
)

forecast = final_model.predict(future)

# Select only the 2026 forecast

next_year = forecast.tail(12).copy()

next_year["claims_forecast"] = (
    next_year["yhat"]
    .clip(lower=0)
    .round()
    .astype(int)
)

print("\nFORECASTED INSURANCE CLAIMS FOR 2026")

print(next_year[
    ["ds", "claims_forecast",
     "yhat_lower", "yhat_upper"]
    ].to_string(index=False)
)


# 7. VISUALIZE THE FORECAST

fig = final_model.plot(forecast)
plt.title("Monthly Insurance Claims Forecast")
plt.xlabel("Year")
plt.ylabel("Number of Claims")
plt.grid(True)
plt.tight_layout()

plt.savefig("claims_forecast.png", dpi=300)



# 8. VISUALIZE TREND AND SEASONALITY

final_model.plot_components(forecast)

plt.tight_layout()
plt.savefig("claims_components.png", dpi=300)


# 9. EXPORT FORECAST RESULTS

next_year[
    ["ds", "claims_forecast", "yhat_lower", "yhat_upper"]
].to_csv("claims_forecast_2026.csv", index=False)

plt.show()

print("\nForecasting completed!")