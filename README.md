# Does Gradient Boosting Outperform Ridge Regression for Predicting Bike-Share Demand?

ESE 4020 final project, University of Pennsylvania. David Constantinescu, Arush Arora, Bianca Nemes.

**Question.** For 24-hour-ahead forecasts of hourly Capital Bikeshare rentals, does XGBoost beat a tuned ridge regression by more than its error bar?

**Answer.** Yes. On the 4,281 test hours of July–December 2012, RMSE is 73.6 rentals/hour for XGBoost, 89.8 for ridge and 106.5 for "same hour last week". The paired difference is −16.2 [−21.1, −11.6] (95% day-block bootstrap). XGBoost wins five of six months; December is a tie. Without weather inputs the gap shrinks to −5.8 [−8.1, −3.6].

## Reproduce

```
python -m pip install -r requirements.txt
python run_all.py
```

This takes about 17 minutes on 2 CPU cores and writes everything to `results/`. Exact numbers require Linux (Python 3.13, NumPy 2.5.3, XGBoost 3.4.1): XGBoost's subsampling differs on Windows.

## Files

- `run_all.py`: runs all steps.
- `src/david.py`: main comparison (Table 1, Figure 1).
- `src/arush.py`: ridge residuals and interactions (Figure 2).
- `src/bianca.py`: no-weather analysis.
- `src/david_secondary.py`: robustness checks.
- `data/hour.csv`: UCI Bike Sharing Dataset (Fanaee-T and Gama, 2013, CC BY 4.0).

## Method

Inputs are hour-by-working-day indicators, weather, and demand lags of 24, 48 and 168 hours. Models are fit on log(1 + rentals) and tuned with expanding-window CV. Testing uses a rolling origin, forecasting each month from July to December 2012 once. Error bars come from 1,000 paired day-block bootstrap resamples. Secondary analyses were specified after the test months had been seen.

AI assistance (Claude) was used to draft code and check text.
