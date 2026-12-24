

# Demand Forecasting and Inventory Planning on Retail Data

**A modular retail demand-forecasting and inventory-planning pipeline using statistical learning, gradient-boosted trees, recurrent neural networks, and inventory decision models.**

[![Project](https://img.shields.io/badge/Project-Supply%20Chain%20Optimization-blue)](https://github.com/theshashi001/Supply-Chain-Optimization)
[![Language](https://img.shields.io/badge/Language-Python-3776AB)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Dataset-M5%20Retail%20Data-orange)](https://www.kaggle.com/competitions/m5-forecasting-accuracy)


---


---

## Part of the Supply Chain Optimization Research Portfolio

This project is one of five interconnected research modules within the **Supply Chain Optimization: Benchmarks and Testbeds for Classical and Learning-Based Methods** initiative.

Explore all five research modules in the central repository:

**[← Back to the Central Supply Chain Optimization Repository](https://github.com/theshashi001/Supply-Chain-Optimization-Benchmarks-and-Testbeds-for-Classical-and-Learning-Based-Methods)**

---


---


## 1. Overview

Retail demand forecasting is an important component of inventory planning. Forecasting errors can translate into excess inventory, stockouts, inefficient replenishment, and increased operating costs.

This project develops a modular pipeline that connects retail time-series data, predictive modelling, forecast aggregation, and inventory-planning calculations.

The implementation includes five forecasting model families:

- Autoregressive Integrated Moving Average (ARIMA)
- Prophet
- Extreme Gradient Boosting (XGBoost)
- Light Gradient-Boosting Machine (LightGBM)
- Long Short-Term Memory networks (LSTM)

The forecasting components are accompanied by feature-engineering routines, recursive multi-step prediction, statistical-comparison experiments, and inventory-planning modules based on Economic Order Quantity (EOQ), safety stock, reorder points, and a linear-programming formulation.

The primary retail dataset used in the project is the **M5 Forecasting dataset**, which contains 30,490 item-store time series and 1,913 historical daily observations in the validation data.

The repository preserves the implementation, generated experimental artifacts, and the limitations identified during examination of the original evaluation pipeline.

## 2. Project scope

The project is organised around three connected components.

| Component | Objective |
|---|---|
| Demand representation | Transform retail sales, calendar information, and prices into modelling-ready time-series data. |
| Forecasting | Implement multiple statistical and machine-learning model families and generate future demand estimates. |
| Inventory planning | Translate demand estimates into EOQ, safety-stock, reorder-point, and ordering-policy calculations. |

The intended workflow is to connect predictive outputs with operational inventory decisions rather than treating forecasting as an isolated regression task.

## 3. System architecture

```mermaid
flowchart TD
    A["M5 Retail Dataset"] --> B["Data Preparation"]
    B --> C["Calendar and Price Integration"]
    C --> D["Temporal Feature Engineering"]
    D --> E["Forecasting Models"]
    E --> F["Recursive Forecast Generation"]
    F --> G["Daily and Weekly Aggregation"]
    G --> H["Inventory Planning"]
    H --> I["EOQ and Safety Stock"]
    H --> J["Reorder Point"]
    H --> K["Linear Programming Experiment"]
    F --> L["Forecast Tables and Visualisations"]
    G --> L
    I --> M["Inventory Outputs"]
    J --> M
    K --> M
```

### Processing stages

1. **Data preparation:** Load retail sales, calendar events, and weekly selling prices.
2. **Feature engineering:** Construct temporal variables, lagged demand features, and rolling statistics.
3. **Model development:** Implement the five forecasting model families.
4. **Forecast generation:** Generate recursive multi-step forecasts using the LightGBM pipeline.
5. **Aggregation:** Produce item-, store-, category-, and other aggregated output tables.
6. **Inventory planning:** Calculate inventory quantities and service-level-related parameters.
7. **Result generation:** Export experiment tables and visualisations.

## 4. Dataset

### Primary dataset: M5 Forecasting

The project uses the M5 retail forecasting dataset released through the Kaggle forecasting competition.

| Dataset component | Description |
|---|---|
| `sales_train_validation.csv` | Historical daily unit sales for item-store combinations. |
| `sales_train_evaluation.csv` | Extended historical sales data for the evaluation setting. |
| `calendar.csv` | Dates, event information, and SNAP indicators. |
| `sell_prices.csv` | Weekly item-store selling prices. |

The M5 validation data contains 30,490 item-store series over 1,913 daily observations.

**Dataset source:** [M5 Forecasting — Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)

The raw datasets are not committed to this repository because of their size. Download the required files and place them in:

```text
src/data/
```

Additional datasets, including Olist files and Historical Product Demand, are present in the development data directory. They are not used for the principal M5 results described in this README.

## 5. Forecasting methodology

### 5.1 Feature engineering

The preprocessing pipeline transforms the original wide-format sales table into a long-format time-series representation.

The implemented feature groups include:

- Calendar features: day, weekday, week, month, quarter, and year.
- Retail identifiers: item, department, category, store, and state.
- Event information: calendar event names and event types.
- Price information: item-store weekly selling prices.
- Lag features: 7-day, 14-day, and 28-day historical demand.
- Rolling statistics: 7-day, 14-day, and 28-day rolling means.

### 5.2 Forecasting model families

| Model | Implementation | Role |
|---|---|---|
| ARIMA | `model_arima.py` | Statistical time-series modelling. |
| Prophet | `model_prophet.py` | Trend and seasonal time-series modelling. |
| XGBoost | `model_xgboost.py` | Gradient-boosted decision-tree regression. |
| LightGBM | `model_lightgbm.py` | Efficient gradient-boosted forecasting. |
| LSTM | `model_lstm.py` | Recurrent neural-network modelling of sequential patterns. |

The main pipeline trains a LightGBM model and uses recursive prediction to produce a 28-day forecast. The other model implementations and comparison routines are maintained as separate experimental components.

**Important:** The presence of multiple model implementations does not imply that every model has been evaluated under an identical, valid forecasting protocol. The original comparison artifacts are documented in Section 9.

## 6. Inventory-planning components

The project includes several approaches for translating demand estimates into inventory-related quantities.

### Economic Order Quantity

The EOQ component implements the classical order-quantity calculation based on demand, ordering cost, and holding cost.

\[
EOQ = \sqrt{\frac{2DS}{H}}
\]

where:

- \(D\) is demand over the relevant planning period.
- \(S\) is the ordering cost per order.
- \(H\) is the holding cost per unit over the same period.

### Safety stock and reorder point

The service-level-based inventory component uses a normal-distribution quantile to calculate safety stock.

\[
SS = z \sigma_d \sqrt{L}
\]

\[
ROP = \bar d L + SS
\]

where:

- \(z\) is the normal quantile associated with the target service level.
- \(\sigma_d\) is demand standard deviation.
- \(L\) is lead time.
- \(\bar d\) is average demand per period.

The implementation generates policy outputs for multiple target service levels.

### Linear-programming experiment

A separate ordering-policy experiment is implemented using `scipy.optimize.linprog`.

The output file retains the historical name `inventory_milp_policy.csv`; however, the supplied formulation is a continuous linear program, not a mixed-integer linear program. It is retained as an experimental implementation rather than presented as a validated inventory optimiser.

## 7. Repository structure

```text
Demand-Forecasting-and-Inventory-Planning-on-Retail-Data/
│
├── src/
│   ├── data/
│   ├── main.py
│   ├── data_prep.py
│   ├── feature_engineering.py
│   ├── forecast_generator.py
│   │
│   ├── model_arima.py
│   ├── model_prophet.py
│   ├── model_xgboost.py
│   ├── model_lightgbm.py
│   ├── model_lstm.py
│   │
│   ├── inventory_eoq.py
│   ├── inventory_optimizer.py
│   ├── inventory_milp.py
│   │
│   ├── statistical_tests.py
│   ├── results_export.py
│   └── ...
│
├── results/
│   ├── figs/
│   ├── model_scores/
│   ├── forecast_output.csv
│   ├── inventory_optimization.csv
│   ├── inventory_eoq_policy.csv
│   ├── inventory_milp_policy.csv
│   └── ...
│
├── .gitignore
└── README.md
```

The structure above highlights the main components; individual scripts and generated files are described in the source code and results directories.

## 8. Generated experimental artifacts

The project produces several categories of output.

| Artifact | Description |
|---|---|
| `forecast_output.csv` | Row-level recursive demand forecasts. |
| `daily_store.csv` | Daily store-level aggregation. |
| `daily_item.csv` | Daily item-level aggregation. |
| `daily_category.csv` | Daily category-level aggregation. |
| `daily_state.csv` | Daily state-level aggregation. |
| `weekly_item.csv` | Weekly item-level forecast aggregation. |
| `weekly_category.csv` | Weekly category-level forecast aggregation. |
| `weekly_total.csv` | Total weekly forecast aggregation. |
| `warehouse_weekly.csv` | Weekly store-level aggregation. |
| `model_performance_final.csv` | Historical model-comparison output. |
| `dm_test_results.csv` | Historical Diebold–Mariano test output. |
| `wilcoxon_results.csv` | Historical Wilcoxon test output. |
| `confidence_intervals.csv` | Historical bootstrap interval output. |
| `inventory_optimization.csv` | Service-level-based inventory quantities. |
| `inventory_eoq_policy.csv` | EOQ-based policy output. |
| `inventory_milp_policy.csv` | Output from the linear-programming experiment. |

### Visualisation artifacts

The `results/figs/` directory contains generated figures covering:

- Forecast error and model-score comparisons.
- Forecast comparisons across horizons.
- Weekly forecast trends.
- Item-level forecast examples.
- Seasonal patterns.
- Service-level and safety-stock relationships.
- Inventory cost and order-frequency distributions.

These are retained as experimental outputs. Their interpretation must follow the evaluation limitations described below.

## 9. Experimental integrity and interpretation

An examination of the original pipeline identified several issues that affect how its saved outputs should be interpreted.

These findings are documented here to distinguish implementation artifacts from defensible empirical conclusions.

| Area | Observation | Interpretation |
|---|---|---|
| Training-data filtering | Applying `dropna()` after merging calendar and lag features substantially reduces the historical training period. | The archived LightGBM run does not represent training on the full M5 history. |
| Forecast comparison | The historical comparison uses a forecast output as the reference values rather than independently observed demand. | The reported RMSE, MAE, and sMAPE should not be interpreted as forecasting accuracy. |
| Statistical testing | The original statistical-test routine simulates residuals from aggregate RMSE values. | The saved significance tests and confidence intervals do not establish differences in predictive performance. |
| Inventory optimisation | The original linear-programming formulation does not correctly connect stock variables to the inventory constraints. | The resulting cost distribution is not evidence of an operationally valid optimisation policy. |
| Demand values | The saved recursive forecast output contains negative predictions. | These values require appropriate treatment before inventory-policy interpretation. |

The historical output files are preserved as part of the project's development record. They should not be used to claim that one forecasting model outperforms another or that a particular inventory policy achieves a validated service level or cost reduction.

No forecasting-accuracy or inventory-cost improvement claim is made from these outputs.

## 10. Reproducibility

### Data preparation

Download the M5 data files and place them in:

```text
src/data/
```

### Main pipeline

Run the main pipeline from the `src` directory:

```bash
cd src
python main.py
```

The pipeline creates the required result directories and writes generated outputs to `results/`.

**Environment note:** A tested and version-pinned `requirements.txt` should be provided alongside the repository before exact environment reproduction is claimed. A Python virtual environment is optional and does not need to be committed.

### Large generated files

The full row-level forecast output is large and is not committed to GitHub. This is an artifact-size decision, not an indication that the output was never generated. The supplied project archive contains the generated forecast output for inspection.

## 11. References

1. Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2022). *M5 accuracy competition: Results, findings, and conclusions*. International Journal of Forecasting, 38(4).
2. Diebold, F. X., and Mariano, R. S. (1995). *Comparing predictive accuracy*. Journal of Business & Economic Statistics, 13(3).
3. Ke, G. et al. (2017). *LightGBM: A highly efficient gradient boosting decision tree*. Advances in Neural Information Processing Systems.
4. Chen, T., and Guestrin, C. (2016). *XGBoost: A scalable tree boosting system*. Proceedings of the ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
5. Taylor, S. J., and Letham, B. (2018). *Forecasting at scale*. The American Statistician, 72(1).
6. Hochreiter, S., and Schmidhuber, J. (1997). *Long short-term memory*. Neural Computation, 9(8).

---

**Project:** [Demand Forecasting and Inventory Planning on Retail Data](https://github.com/theshashi001/Demand-Forecasting-and-Inventory-Planning-on-Retail-Data)

**Research portfolio:** [Supply Chain Optimization](https://github.com/theshashi001/Supply-Chain-Optimization-Benchmarks-and-Testbeds-for-Classical-and-Learning-Based-Methods)

