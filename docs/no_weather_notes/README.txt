NO-WEATHER SENSITIVITY ANALYSIS — matched package versions
Secondary analysis specified after the original test months were observed.

Environment: Python 3.13.5, NumPy 2.5.3, XGBoost 3.4.1, SciPy 1.17.0,
Matplotlib 3.10.8, Linux x86_64 (AMD EPYC), two XGBoost threads.
Original source commit: d5723afe122075d2a87f95080ba988a531f6b598.
Original baseline.py and david.py unchanged.

To reproduce, place hour.csv from UCI Bike Sharing Dataset in the same directory.
Install the above Python packages in a compatible environment.
Run:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python david.py
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python bianca.py 6 david_predictions.csv

All six monthly and pooled RMSE values and paired XGBoost-minus-ridge intervals
match Table 1 to one decimal place. No-weather results replace earlier run using
NumPy 2.3.5 and XGBoost 3.1.3. Weather-effect intervals are computed from paired
saved predictions (rounded to three decimal places) using identical day-block
resamples. Do not replace primary Table 1 with secondary analyses.

AI assistance was used for code drafting, execution, and summarization; review
and independently verify before submission and disclose assistance as required.
