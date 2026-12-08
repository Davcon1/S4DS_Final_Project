# Does Gradient Boosting Outperform Ridge Regression for Predicting Bike-Share Demand?

Final project for ESE 4020, Statistics for Data Science, University of Pennsylvania.
David Constantinescu, Arush Arora, Bianca Nemes.

**Question.** For 24-hour-ahead forecasts of hourly Capital Bikeshare rentals, does gradient
boosting (XGBoost) outperform a tuned ridge regression, and does the gap exceed its error bar?

**Answer.** Yes. Pooled over the 4,281 test hours of July to December 2012, XGBoost's RMSE is
73.6 rentals per hour, against 89.8 for ridge and 106.5 for "same hour last week". The paired
difference is −16.2 rentals per hour, with a 95% day-block bootstrap interval of
[−21.1, −11.6]. XGBoost is better in five of the six months, and December is a tie. Checks
run after the test months were seen leave this in place, but without weather inputs the gap
shrinks to −5.8 [−8.1, −3.6].

## Layout

```
run_all.py          runs every analysis in order and writes results/ (start here)
requirements.txt    package versions behind the paper's numbers
src/
  baseline.py       data loading, lags, features, ridge, folds, bootstrap; July checkpoint
  david.py          main comparison: naive, ridge, XGBoost over six rolling-origin months
  arush.py          ridge residuals by hour and interactions (Figure 2); "secondary" mode:
                    interactions on the test months, smearing correction, errors relative to demand
  bianca.py         no-weather sensitivity analysis
  david_secondary.py  integer hour, other seeds, out-of-fold smearing, no-weather month counts
data/
  hour.csv          UCI Bike Sharing Dataset, hourly file (unchanged)
  Readme.txt        the dataset's own readme, with its licence and citation
results/            every output of run_all.py: JSON results, prediction CSVs, figures
  logs/             the printed output of each step
paper/              LaTeX source, NeurIPS 2026 style file, and the two figures it uses
slides/             slides for the 5-minute video
docs/               proposal, July checkpoint, first draft, and the no-weather run notes
```

## Reproduce

```
python -m pip install -r requirements.txt
python run_all.py
```

`run_all.py` copies `data/hour.csv` into `results/`, runs each step there, saves each step's
printed output in `results/logs/`, removes the copy, and copies `david.png` and `arush.png`
into `paper/`. The whole run takes about 17 minutes on 2 CPU cores. To run only some steps:
`python run_all.py bianca secondary` (steps: `david`, `arush`, `arush2`, `bianca`,
`secondary`, and `checkpoint`, which is not run by default).

To run a script by hand, run it from a folder that holds `hour.csv` and the outputs it reads,
for example `results/` after copying `data/hour.csv` there:
`cd results && python ../src/david.py`.

**Use Linux for exact numbers.** The paper's numbers were made on Linux x86_64 with
Python 3.13, NumPy 2.5.3 and XGBoost 3.4.1, with `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=2` (`run_all.py` sets both). With the same versions on Windows, XGBoost's
row and column subsampling draws different random numbers, so its fits differ;
`david_secondary.py` checks for this and stops.

## What makes what

| Result in the paper | Step | Script | Output in `results/` |
|---|---|---|---|
| Table 1, Figure 1, appendix table of tuning choices and MAE | `david` | `src/david.py` | `david_results.json`, `david_predictions.csv`, `david.png` |
| Figure 2 (residuals by hour, inner CV only) | `arush` | `src/arush.py` | `arush.png` |
| Secondary rows: hour-by-lag interactions; smearing for ridge, XGBoost and both; errors relative to mean demand | `arush2` | `src/arush.py secondary` | `arush_results.json` |
| Secondary rows: no weather | `bianca` | `src/bianca.py 6 david_predictions.csv` | `bianca_results.json`, `bianca_predictions.csv`, `bianca.png` |
| Secondary rows: integer hour, four other seeds, out-of-fold smearing, month counts without weather | `secondary` | `src/david_secondary.py` | `david_secondary_results.json`, `david_secondary_predictions.csv` |
| July checkpoint (not in the paper) | `checkpoint` | `src/baseline.py` | `baseline.png` |

All secondary analyses were specified after the six test months had been seen. They use the
same rows, folds, tuning budget and bootstrap resamples as Table 1, and Table 1 remains the answer.

## Method in brief

- **Data:** 17,379 hourly rows from 2011 and 2012; 165 hours are missing. Demand lags of 24, 48
  and 168 hours are looked up by clock time, which leaves 16,831 usable rows.
- **Inputs:** 58 columns: 48 hour-by-working-day indicators, 3 weather indicators,
  4 weather measurements, and the 3 lags as log(1 + count). The observed weather is treated as
  a perfect forecast.
- **Models:** "same hour last week" as the floor; ridge regression and XGBoost on log(1 + rentals).
- **Tuning:** five expanding-window folds inside each training window. Ridge tries 15 penalties;
  XGBoost tries 30 random settings, drawn once and reused at every origin.
- **Test:** rolling origin. The models train up to June 2012 and forecast July, then add July and
  forecast August, and so on through December. Each month is forecast once.
- **Error bars:** whole test days are resampled 1,000 times (seed 0), with the same days for
  every model, so differences are paired. An interval that contains zero is reported as a tie.

## Data

UCI Bike Sharing Dataset (Fanaee-T and Gama, 2013),
https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset, licensed CC BY 4.0. See
`data/Readme.txt`.

## Who did what

- **David:** data pipeline and XGBoost (`david.py`), figures, secondary XGBoost variants
  (`david_secondary.py`), this repository and `run_all.py`, writing.
- **Arush:** ridge baselines, residuals by hour and hour-by-lag interactions, secondary ridge
  variants, smearing and errors relative to demand (`arush.py`), writing.
- **Bianca:** no-weather sensitivity analysis (`bianca.py`), a re-run of Table 1 with matched
  package versions, writing.

AI assistance (Claude) was used to draft code and check text; see the acknowledgements in the paper.
