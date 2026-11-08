# Insurance Claims Forecasting with Prophet

A Python practice project that uses **Meta Prophet** to forecast monthly insurance claim counts. It generates synthetic historical claims, evaluates forecast accuracy on a holdout year, and predicts the next 12 months.

> **Learning project:** The dataset is simulated. Results are for understanding time-series forecasting and should not be used directly for pricing, reserving, or business decisions.

## Project at a glance

| Item               | Description                                               |
| ------------------ | --------------------------------------------------------- |
| Main script        | `model.py`                                                |
| Forecast target    | Monthly number of insurance claims                        |
| Historical period  | January 2021–December 2025 (60 months)                    |
| Training period    | January 2021–December 2024 (48 months)                    |
| Test period        | January–December 2025 (12 months)                         |
| Forecast period    | January–December 2026 (12 months)                         |
| Forecasting tool   | Prophet                                                   |
| Evaluation metrics | Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) |
| Inputs             | Synthetic data generated within `model.py`                |

## Prerequisites

- Python installed (this project was set up using **Python 3.13.5**).
- VS Code with the Python extension, or another Python editor.
- A Python virtual environment with `prophet`, `pandas`, `numpy`, and `matplotlib` installed.

### Set up in VS Code (Windows / Git Bash)

Open the **Actuarial - Prophet** project folder in VS Code. If you want to use the virtual environment you previously created in your Windows home directory, activate it in Git Bash:

```bash
source "$HOME/.venv/Scripts/activate"
```

Alternatively, create a **project-specific** virtual environment:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install prophet pandas numpy matplotlib plotly
```

In VS Code, press **Ctrl + Shift + P** → **Python: Select Interpreter** and choose the Python executable associated with your active environment. For a project-specific environment, select `.venv/Scripts/python.exe`.

Check that Prophet is available:

```bash
python -c 'from prophet import Prophet; print("Prophet is working")'
```

> Git Bash uses `source .venv/Scripts/activate`. The Windows PowerShell activation command (`Activate.ps1`) is **not** a Git Bash command.

## Run the model

From the directory containing `model.py`, run:

```bash
python model.py
```

The script prints a preview of the historical claims data, MAE and RMSE for the 2025 holdout period, and the 2026 monthly claim forecasts.

### Generated files

| File                        | Contents                                                                      |
| --------------------------- | ----------------------------------------------------------------------------- |
| `claims_forecast.png`       | Historical observations, fitted values, future forecast, and uncertainty band |
| `claims_components.png`     | Prophet's estimated trend and seasonal components                             |
| `insurance_claims_2026.csv` | Forecast dates, rounded claim counts, and lower/upper uncertainty estimates   |

All three files are written to the current working directory when `model.py` runs successfully.

Once you've run the script, the saved charts can be previewed below in Typedown or another Markdown editor, provided the image files are in the same folder as this README.

![Insurance claims forecast](claims_forecast.png "Claims Forecast")

![Forecast components](claims_components.png "Claims Components")

## How `model.py` works

1. **Generate synthetic data.** Create 60 monthly observations from January 2021 to December 2025. Claim counts are sampled from a Poisson distribution with an upward trend and a repeating annual pattern.
2. **Split chronologically.** Train on the first 48 months (2021–2024) and reserve the final 12 months (2025) for testing. This avoids training on future observations.
3. **Fit Prophet.** Use yearly seasonality; disable weekly and daily seasonality because the observations are monthly.
4. **Evaluate the holdout year.** Forecast 2025 and calculate MAE and RMSE by comparing predictions with actual simulated counts.
5. **Refit on all available data.** Train another Prophet model on all 60 months (2021–2025).
6. **Forecast 2026.** Predict 12 additional months and round nonnegative point estimates to whole-claim counts.
7. **Export results.** Save forecast visualizations and a CSV for further analysis.

### Synthetic claims process

The simulation assumes the expected claim count in month \(t\) follows:

$$
\lambda_t = 100 + 1.5t + 20\sin\left(\frac{2\pi t}{12}\right), \qquad t=0,1,\ldots,59
$$

Actual simulated counts are generated as:

$$
N_t \sim \operatorname{Poisson}(\lambda_t)
$$

The upward term introduces gradual growth; the sine term creates an annual seasonal cycle; the Poisson distribution adds random variability to monthly counts.

## Interpreting the results

| Field / metric             | Meaning                                                                           |
| -------------------------- | --------------------------------------------------------------------------------- |
| `ds`                       | Observation or forecast month                                                     |
| `y`                        | Observed claim count in the simulated data                                        |
| `yhat`                     | Prophet's point forecast (may be fractional)                                      |
| `claims_forecast`          | `yhat` clipped at zero and rounded to a whole number                              |
| `yhat_lower`, `yhat_upper` | Lower and upper Prophet uncertainty bounds                                        |
| **MAE**                    | Average absolute difference between the 2025 actual and forecast claim counts     |
| **RMSE**                   | Square root of the average squared forecast error; more sensitive to large misses |

The metrics are calculated as:

$$
\mathrm{MAE}=\frac{1}{n}\sum_{t=1}^{n}\left|y_t-\hat y_t\right|
$$

$$
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{t=1}^{n}\left(y_t-\hat y_t\right)^2}
$$

Here \(n=12\) for the 2025 test period. Smaller values are better *when comparing forecasts on the same dataset and time horizon*.

### Actuarial interpretation

A claim-count forecast is a **frequency** forecast. For a simple aggregate expected claims cost estimate, combine it with an assumed average severity:

$$
E[S] = E[N]\times E[X]
$$

where \(E[N]\) is expected claim count, \(E[X]\) is expected cost per claim, and \(E[S]\) is expected total claims cost. For example, a hypothetical average severity of **KES 25,000** can be multiplied by a chosen forecast claim count to create a basic loss-cost scenario. This additional calculation is an exercise; it is **not** performed automatically in `model.py`.

## Suggested practice tasks

- [ ] Change the forecast horizon from 12 to 24 months. Update the forecast-year filtering and output filename accordingly.
- [ ] Increase the synthetic monthly growth term from `1.5` to `3` and compare forecasts.
- [ ] Increase the seasonal amplitude from `20` to `40` and inspect the component plot.
- [ ] Calculate total predicted claim counts for 2026.
- [ ] Estimate aggregate claim cost with an assumed average claim severity.
- [ ] Compare Prophet against a simple baseline, such as a seasonal naïve forecast.
- [ ] Replace simulated data with a real, anonymized monthly claims dataset.

## Important limitations

- **Synthetic data:** Good test performance on simulated observations does not imply performance on real insurance portfolios.
- **Claim counts:** Prophet models a continuous-valued target; it is not a Poisson regression. Rounded point forecasts are useful for presentation, but they do not make the underlying predictive distribution a count model.
- **Uncertainty:** The configured `interval_width=0.95` gives Prophet's nominal uncertainty interval, not a guarantee of 95% coverage for future claim counts. Lower bounds may be negative and should be handled appropriately if used in count-based reporting.
- **Exposure:** This exercise forecasts raw claim counts without accounting for changes in insured exposure. For operational actuarial work, investigate claim frequency **per exposure unit**.
- **Model validation:** One 12-month holdout is a starting point. Consider rolling-origin backtesting, residual analysis, and alternative count models before relying on forecasts.

## Troubleshooting

**`ModuleNotFoundError: No module named 'prophet'`** means the script is running with a Python interpreter that doesn't have Prophet installed. Activate the correct environment and confirm its location:

```bash
which python
python -m pip show prophet
```

In VS Code, use **Python: Select Interpreter** to select the matching `.venv/Scripts/python.exe`. If your current terminal shows `C:/Python313/python.exe` rather than the environment interpreter, Prophet installed elsewhere will not be available in that session.

**`can't open file ...`** means the script's filename or directory doesn't match the command. Check that the file is saved as **`model.py`** and run `python model.py` from its directory.

## Project notes

**Observations:** _Add your results and interpretations here after running the model._

**Improvements to try:** _Document changes to parameters, metrics, and forecasting performance here._

---

*Project: Actuarial – Prophet | Tooling: Python, Prophet, pandas, NumPy, Matplotlib | Documentation: Markdown / Typedown*
