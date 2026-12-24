# Demand Forecasting and Inventory Planning on Retail Data

> **Part of a larger research initiative:** [Supply Chain Optimization](https://github.com/theshashi001/Supply-Chain-Optimization)

**Module 01 of 05 · Supply Chain Optimization** · [Overview](../README.md)

## Abstract

This module builds a demand-forecasting and inventory-planning pipeline on the M5 Walmart retail data (30,490
item-store series, 1,913 days). It implements five forecasting model families (ARIMA, Prophet, XGBoost, LightGBM,
LSTM), feature engineering, statistical comparison tests, and inventory policies (EOQ with safety stock and a linear
program for ordering). **The reported forecasting results are not valid, and I do not use them.** An audit of my
own code found that the headline comparison scores models against a forecast file instead of observed sales, that
the main model is trained on only 4 days of history because of a `dropna()` call, and that the significance tests are
computed on random numbers simulated from each model's RMSE. This README documents what the pipeline contains, what the
audit found (reproducible with `audit/audit_forecasting.py`), and what a valid evaluation requires. No claim about
forecasting accuracy is made.

## Key findings of the audit

| # | Finding | Evidence |
|---|---|---|
| 1 | The "actual demand" in the final comparison is LightGBM's own forecast, not observed sales: all 792,260 values are non-integers and 2.9% are negative (minimum -7.88), while M5 sales are non-negative integers | `audit_log.txt` [2] |
| 2 | `df.dropna()` keeps only days on which two calendar events coincide: 5 of 1,969 days, and 4 of them inside the sales range. The main LightGBM model is therefore trained on 4 distinct days | `audit_log.txt` [1] |
| 3 | The Diebold-Mariano test, Wilcoxon test and bootstrap confidence intervals use residuals drawn as `np.random.normal(0, RMSE)`, as a code comment states, so they contain no information about the models | `audit_log.txt` [3] |
| 4 | The models are scored on different data: tree models on the last 20% of all rows, ARIMA on 20 items, Prophet and LSTM on 10 items each, so RMSE values are not comparable | `audit_log.txt` [5] |
| 5 | The inventory "MILP" is a continuous linear program (`scipy.optimize.linprog`), the holding and ordering costs in its cost vector are assigned to the wrong variable blocks, and it has no stock-balance constraint | `audit_log.txt` [4] |

## 1. Problem

**Forecasting.** Predict daily unit sales per item and store over a 28-day horizon, using calendar events, prices and
lagged sales. **Inventory.** Convert forecasts into ordering policies that balance holding and ordering costs against a
target service level.

## 2. Data

| File | Content |
|---|---|
| `calendar.csv` | 1,969 days (2011-01-29 to 2016-06-19), events, SNAP flags |
| `sales_train_validation.csv`, `sales_train_evaluation.csv` | Daily unit sales per item-store series (M5) |
| `sell_prices.csv` | Weekly prices per item and store |
| Olist files, `Historical Product Demand.csv` | Present in the data folder and referenced by some scripts; not used by the results reported here |

The raw files (about 600 MB) are not stored in the repository. Download M5 from Kaggle ("M5 Forecasting - Accuracy") into
`src/data/`.

## 3. Methods

| Module | Content |
|---|---|
| `data_prep.py`, `feature_engineering.py` | Melt to long format, merge calendar and prices, lag and rolling features |
| `model_arima.py`, `model_prophet.py`, `model_xgboost.py`, `model_lightgbm.py`, `model_lstm.py` | The five model families (LightGBM learning rate 0.05; LSTM sequence length 12, 20 epochs) |
| `forecast_generator.py` | Recursive 28-day forecast |
| `weekly_*.py`, `aggregate_*.py` | Weekly and aggregated variants |
| `statistical_tests.py` | Diebold-Mariano, Wilcoxon, bootstrap confidence intervals |
| `inventory_eoq.py`, `inventory_optimizer.py`, `inventory_milp.py`, `compare_inventory.py` | EOQ, safety stock and reorder point at several service levels, linear program |
| `results_export.py`, `plot_*.py` | Result tables and figures |

## 4. Results as originally reported (not valid, shown for transparency)

`model_performance_final.csv` reports, against the forecast file described in finding 1:

| Model | RMSE | MAE | sMAPE |
|---|---|---|---|
| XGBoost | 1.07 | 0.43 | 66.1 |
| LightGBM | 1.09 | 0.52 | 72.3 |
| LSTM | 4.04 | 1.09 | 83.6 |
| Prophet | 4.25 | 1.54 | 107.3 |
| ARIMA | 6.75 | 2.09 | 73.5 |

These numbers measure how closely each model reproduces LightGBM's output on different subsets, not forecasting
accuracy. The accompanying tests are internally inconsistent, which is what simulated residuals produce: the
Diebold-Mariano test calls XGBoost significantly better than LSTM, Prophet and ARIMA (p < 0.001), while the Wilcoxon test finds no
significant difference for any pair (p = 0.24 to 0.97). An earlier file, `model_performance.csv`, comes from a different
experiment (weekly category totals with only week and year as features, trained on the rows it is then scored on) and
should not be cited either. Figures in `results/figs/` and the inventory policies derived from `forecast_output.csv`
inherit these problems; in particular some forecast demands are negative, which breaks EOQ.

## 5. What a valid evaluation looks like

1. **Train on history, test on the future.** Hold out the last 28 days (and optionally earlier rolling origins), fit on
   everything before, and score against observed sales.
2. **Keep every series.** Replace `dropna()` with imputation of missing event columns (an event name of "none") and
   drop only rows where lags are undefined; compute rolling features per series.
3. **Same test set for all models.** Score all five families on identical series and dates, against baselines
   (seasonal naive, moving average) that a model must beat.
4. **Use the M5 metric.** Report WRMSSE alongside RMSE, with per-series errors.
5. **Test with real errors.** Run Diebold-Mariano and bootstrap on the actual forecast errors.
6. **Fix the optimiser.** Use integer ordering decisions, a stock-balance constraint, and costs on the right variables.

## 6. Reproducibility

```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Place the M5 files in `src/data/`, then run from `src/`: `main.py` (pipeline), `results_export.py` (tables),
`statistical_tests.py`, `inventory_optimizer.py`. To reproduce every statement in Section 4 and the audit table:
`python audit/audit_forecasting.py` (reads `src/data/calendar.csv`, `results/forecast_output.csv` and the source files;
the log is in `results/audit/audit_log.txt`). `results/forecast_output.csv` is 140 MB, above GitHub's file limit, so it is
not committed; the audit skips check [2] when it is absent and the log shows the result from the original file.

## 7. Roadmap and what to expect

These are expectations, not results.

- **Rebuilt evaluation first.** I expect the corrected, time-based holdout to give much larger errors than the 1.07
  RMSE above, because that number measured agreement with a model output. Gradient-boosted trees will probably beat the
  statistical baselines on this data, but the margin over a seasonal-naive baseline is the open question.
- **Valid tests.** Real forecast errors will either support or fail to support the claim that the models differ.
- **A working inventory policy.** With non-negative forecasts and a correct optimiser, the safety-stock and
  linear-program policies can be compared on service level and cost.
- **Link to the other modules.** The forecasts then feed the inventory simulator of module 04.

## References

- Makridakis, S., Spiliotis, E., Assimakopoulos, V. (2022). M5 accuracy competition: results, findings, and
  conclusions. *International Journal of Forecasting*, 38(4).
- Diebold, F. X., Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*, 13(3).
- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS.*
- Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *KDD.*
- Taylor, S. J., Letham, B. (2018). Forecasting at scale. *The American Statistician*, 72(1).
- Hochreiter, S., Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8).
