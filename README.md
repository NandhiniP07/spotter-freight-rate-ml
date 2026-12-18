# Spotter Freight Rate Prediction Challenge

End-to-end machine learning regression solution predicting truckload freight `posted_rate` ($) from historical shipment records (`data/train_test.csv`, Jan–Oct 2025), generating predictions for 12,000 unseen shipments (`data/validation.csv`, Nov–Dec 2025) and daily December 2025 rates for the fixed **Lexington → Fort Wayne** lane (`data/december_chart_inputs.csv`).

## Key Findings & Design Highlights

1. **Corrupted `quote_signal` Regime Drift (Dropped)**: In Months 1, 2, 3, 6, and 9, `quote_signal` closely tracks `posted_rate / distance` ($r \approx +0.996$). In Months 4, 5, 7, and 10, it is sign-inverted ($r \approx -0.993$). In Month 8 and throughout `validation.csv` (Nov–Dec), `quote_signal` collapses into uncorrelated noise ($r(\text{distance}, \text{quote\_signal}) \approx 0.01$). Dropping `quote_signal` prevents catastrophic overfitting (improving Month-8 noise-regime Clean RMSE from `$132.31` to `$46.22`).
2. **Sign-Flipped & Missing Weights**: `weight` contains 292 negative values in `train_test.csv` and 145 in `validation.csv` (exact mirror range `[-47,500, -5,000]`). Recovering `abs(weight)` restores positive rate correlation, and missing values are imputed with training-fold medians.
3. **8 Unseen Cities in Validation**: `validation.csv` introduces 8 cities never seen in `train_test.csv` (`Chicago`, `Jackson`, `San Diego`, `Charlotte`, `Norfolk`, `Allentown`, `Knoxville`, `Laredo`). Rather than encoding city names, we engineer continuous geographic features (`pickup_lat/lon`, `delivery_lat/lon`, coordinate deltas, midpoint, Haversine distance, circuity ratio, and compass bearing), which generalize cleanly to unseen cities.
4. **Target Outliers (1.41%)**: 675 training rows exhibit extreme `rate / mile` anomalies (`< 1.2` or `> 3.8 $/mi`, up to `14.1 $/mi`). Training on cleaned `log(posted_rate / distance)` (without removing outliers from validation folds) stabilizes predictions across both clean and unfiltered evaluations.
5. **Hybrid Architecture for Future Extrapolation**: Standard tree models freeze at the maximum training date (`2025-10-31`) and cannot extrapolate the secular upward trend (`+7.2%/yr`) or late-December Q4-end capacity tightening (`~+3.7%` surge). Our **Hybrid LightGBM + Temporal Ridge** model uses alternating residual boosting:
   - **LightGBM Spatial & Load Surface**: Captures non-linear interactions across distance, weight, equipment tier (`Dry Van`, `Flatbed`, `Reefer`), and geography.
   - **Temporal Ridge Regression**: Extrapolates `market_index`, linear time trend (`t_norm`), day-of-week harmonics, and quarter-end exponential ramps (`exp(-days_to_q_end / tau)`). Missing `market_index` values (and December fixed-lane inputs) are imputed/forecasted using a leak-free Fourier-date `Ridge` model (`val_R2 = 0.903`, `MAE = 0.0194`).

## Project Structure

```text
spotter-freight-rate-ml/
├── data/
│   ├── train_test.csv                      # 48,000 labeled historical loads (Jan–Oct 2025)
│   ├── validation.csv                      # 12,000 unseen evaluation loads (Nov–Dec 2025)
│   ├── validation_predictions_template.csv # Output ID template
│   └── december_chart_inputs.csv           # 31 daily fixed-lane inputs (Dec 2025)
├── src/
│   ├── eda.py                              # Exploratory data analysis
│   ├── data_prep.py                        # Leak-free cleaning, imputation & feature engineering
│   ├── models.py                           # Linear, Spline Ridge, RF, GBDTs & Hybrid models
│   ├── evaluate.py                         # 3-fold expanding-window CV, city & ablation checks
│   ├── train_and_predict.py                # Trains final model & writes submission CSVs
│   ├── make_report_charts.py               # Generates diagnostic figures for report
│   └── generate_report.py                  # Builds PDF and DOCX technical reports
├── tests/
│   └── test_pipeline.py                    # Unit tests for preprocessing & leakage guards
├── scorer_results/
│   └── candidate_december.png              # Official December 2025 chart from score.py
├── score.py                                # Official Spotter validation & charting script
├── validation_predictions.csv              # Final 12,000 predictions
├── Spotter_Freight_Rate_Report.pdf         # Technical report (PDF)
├── Spotter_Freight_Rate_Report.docx        # Technical report (DOCX)
├── Loom_Video_Script.md                    # 2–3 minute Loom presentation script
└── requirements.txt                        # Python dependencies
```

## Validation Results (3-Fold Expanding-Window CV)

| Model | Clean RMSE ($) | Clean MAE ($) | Clean MAPE | Clean R² | Full MAE ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | $92.85 | $63.62 | 2.67% | 0.99523 | $117.40 |
| HistGradientBoosting | $70.26 | $48.69 | 2.05% | 0.99738 | $102.60 |
| LightGBM (Pure) | $69.27 | $48.17 | 2.04% | 0.99746 | $102.08 |
| Ridge (Linear Basis) | $68.29 | $47.12 | 2.04% | 0.99753 | $101.01 |
| XGBoost (Pure) | $66.98 | $46.69 | 1.99% | 0.99762 | $100.62 |
| Ridge + Splines | $58.13 | $39.14 | 1.64% | 0.99821 | $93.13 |
| Hybrid HGBR + Temporal Ridge | $56.81 | $38.32 | 1.62% | 0.99829 | $92.32 |
| Hybrid XGBoost + Temporal Ridge | $56.36 | $37.91 | 1.60% | 0.99831 | $91.91 |
| **Hybrid LightGBM + Temporal Ridge (Selected)** | **$56.10** | **$37.76** | **1.59%** | **0.99833** | **$91.77** |
| Ensemble (Hybrid LGBM+XGB+HGBR) | $56.07 | $37.71 | 1.59% | 0.99833 | $91.72 |

## Setup & Execution

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Run unit tests
python -m unittest discover -s tests

# 3. Run exploratory data analysis (optional)
python src/eda.py

# 4. Run 3-fold expanding-window CV & ablation checks
python src/evaluate.py

# 5. Train final model & generate validation_predictions.csv + december_chart_inputs.csv
python src/train_and_predict.py

# 6. Run official Spotter scorer
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
