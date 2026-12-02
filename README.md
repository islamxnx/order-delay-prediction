# Order Delay Prediction

Personal data-science project: predict whether an e-commerce order will arrive late.

Built with Python, pandas, scikit-learn, SciPy and matplotlib.

## Data

Public "E-Commerce Shipping Data" (Kaggle, *Customer Analytics*):
https://www.kaggle.com/datasets/prachi13/customer-analytics

`data/Train.csv` (downloaded automatically on the first run from a public copy of the dataset) - 8,799 orders, 10 features (warehouse block, shipment mode,
customer care calls, rating, product cost, prior purchases, product importance,
discount offered, weight) and the label `ArrivedLate` (Yes/No).
59.7% of the orders in the data arrived late.

## What the script does

`order_delay_prediction.py` runs the full analysis end to end:

1. **EDA** - class balance, numeric summaries, late rate per category.
2. **Statistical tests**
   - Group differences late vs on-time: Welch t-test + Mann-Whitney U per numeric feature.
   - Chi-square association for categorical features.
   - Correlation of each numeric feature with the lateness label.
   - Outlier share per numeric feature (1.5xIQR rule).
3. **Modeling** (80/20 stratified split)
   - Baseline: Logistic Regression.
   - Comparison: Random Forest, Gradient Boosting.
4. **Evaluation** - confusion matrix, accuracy, precision, recall, F1, ROC-AUC.
5. **Threshold analysis** - sweeping the decision threshold to balance
   false alarms (on-time orders flagged late) against missed cases
   (late orders we fail to catch).

## Results (test set, 1,760 orders)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.626 | 0.695 | 0.664 | 0.679 | 0.701 |
| Random Forest | 0.643 | 0.732 | 0.634 | 0.680 | 0.724 |
| Gradient Boosting | 0.671 | 0.843 | 0.551 | 0.667 | **0.741** |

Best model by ROC-AUC: **Gradient Boosting**.

Confusion matrix at the default 0.50 threshold (test set):
TN=602, FP=108, FN=471, TP=579 - very precise when it flags a delay,
but it misses almost half of the late orders.

Threshold trade-off (Gradient Boosting):
- Threshold 0.50: precision 0.84, recall 0.55 (few false alarms, many missed delays).
- Threshold 0.40: precision 0.63, recall 0.89 - catches most late orders,
  at the cost of more false alarms.
- The choice depends on the business cost: if missing a late order is worse
  than a false alarm, a threshold near 0.40 is the better operating point.

Key statistical findings:
- `Discount_offered` is strongly associated with lateness (r=+0.40, p~0):
  heavily discounted orders arrive late far more often.
- `Weight_in_gms` is negatively associated (r=-0.27, p=2.7e-147):
  heavier orders arrive late less often.
- Warehouse block, shipment mode and gender show no significant association
  (chi-square p > 0.6); product importance is weakly significant (p=0.002).

## How to run

```bash
pip install -r requirements.txt
python order_delay_prediction.py
```

Outputs land in `results/`: metrics CSVs, the statistical tests JSON,
ROC curves, the confusion matrix, the threshold trade-off chart,
and a full run log.

## Files

- `order_delay_prediction.py` - the whole pipeline (EDA, tests, models, evaluation).
- `results/` - metrics, figures (SVG) and the run log.
- `requirements.txt` - dependencies.
