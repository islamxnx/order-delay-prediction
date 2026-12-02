"""
Order Delay Prediction
======================
Predict whether an e-commerce order will arrive late, using the public
"E-Commerce Shipping Data" dataset (Kaggle: Customer Analytics).

Pipeline:
  1. Exploratory data analysis (EDA)
  2. Statistical tests (group differences, association, correlation, outliers)
  3. Baseline model: Logistic Regression
  4. Comparison models: Random Forest, Gradient Boosting
  5. Evaluation: confusion matrix, ROC-AUC, precision / recall / F1
  6. Threshold analysis: choosing a decision threshold that balances
     false alarms (flagging an on-time order as late) against
     missed cases (a late order we failed to catch)

Run:
  python order_delay_prediction.py
Outputs are written to results/ (metrics + figures) and printed to stdout.
"""

import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = os.path.join("data", "Train.csv")
RESULTS_DIR = "results"
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "Customer_care_calls", "Customer_rating", "Cost_of_the_Product",
    "Prior_purchases", "Discount_offered", "Weight_in_gms",
]
CATEGORICAL_FEATURES = [
    "Warehouse_block", "Mode_of_Shipment", "Product_importance", "Gender",
]
TARGET = "ArrivedLate"


DATA_URL = ("https://raw.githubusercontent.com/jkapila/mltreelib/main/"
            "benchmarks/elo_cla_data/E-CommereShippingData_train.csv")


def load_data():
    # The dataset is a public copy of the Kaggle E-Commerce Shipping data.
    # If data/Train.csv is not present, download it.
    if not os.path.exists(DATA_PATH):
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        pd.read_csv(DATA_URL).to_csv(DATA_PATH, index=False)
    df = pd.read_csv(DATA_PATH)
    df["late"] = (df[TARGET] == "Yes").astype(int)
    return df


# ---------------------------------------------------------------------------
# 1. EDA
# ---------------------------------------------------------------------------
def run_eda(df):
    print("=" * 70)
    print("1. EXPLORATORY DATA ANALYSIS")
    print("=" * 70)
    print(f"Rows: {len(df)}, features: {len(df.columns) - 2}")
    print(f"Late deliveries: {df['late'].sum()} ({df['late'].mean():.1%})")
    print(f"On-time:        {(1 - df['late']).sum()} ({1 - df['late'].mean():.1%})")

    print("\nNumeric features (mean / median / std):")
    print(df[NUMERIC_FEATURES].describe().loc[["mean", "50%", "std"]].round(2).to_string())

    print("\nLate rate by category:")
    for col in CATEGORICAL_FEATURES:
        rate = df.groupby(col)["late"].mean().sort_values(ascending=False)
        for k, v in rate.items():
            print(f"  {col:18s} {str(k):10s} late rate {v:.1%}")


# ---------------------------------------------------------------------------
# 2. Statistical tests
# ---------------------------------------------------------------------------
def run_stats_tests(df):
    print("\n" + "=" * 70)
    print("2. STATISTICAL TESTS")
    print("=" * 70)
    late = df[df["late"] == 1]
    ontime = df[df["late"] == 0]

    print("\n2.1 Group differences (late vs on-time), numeric features:")
    print(f"    {'feature':22s} {'late mean':>10s} {'ontime mean':>12s} {'t-test p':>10s} {'MWU p':>10s}")
    stat_rows = []
    for col in NUMERIC_FEATURES:
        t_p = stats.ttest_ind(late[col], ontime[col], equal_var=False).pvalue
        u_p = stats.mannwhitneyu(late[col], ontime[col], alternative="two-sided").pvalue
        stat_rows.append({"feature": col, "late_mean": late[col].mean(),
                          "ontime_mean": ontime[col].mean(),
                          "ttest_p": t_p, "mwu_p": u_p})
        print(f"    {col:22s} {late[col].mean():>10.2f} {ontime[col].mean():>12.2f} "
              f"{t_p:>10.2e} {u_p:>10.2e}")

    print("\n2.2 Association with lateness (chi-square), categorical features:")
    chi_rows = []
    for col in CATEGORICAL_FEATURES:
        table = pd.crosstab(df[col], df["late"])
        chi2, p, dof, _ = stats.chi2_contingency(table)
        chi_rows.append({"feature": col, "chi2": chi2, "p_value": p, "dof": dof})
        print(f"    {col:22s} chi2={chi2:10.2f}  p={p:.2e}")

    print("\n2.3 Correlation with lateness (point-biserial = Pearson on 0/1 label):")
    corr_rows = []
    for col in NUMERIC_FEATURES:
        r, p = stats.pearsonr(df[col], df["late"])
        corr_rows.append({"feature": col, "r": r, "p_value": p})
        print(f"    {col:22s} r={r:+.3f}  p={p:.2e}")

    print("\n2.4 Outliers (IQR rule, share of rows outside 1.5xIQR fences):")
    out_rows = []
    for col in NUMERIC_FEATURES:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        share = ((df[col] < lo) | (df[col] > hi)).mean()
        out_rows.append({"feature": col, "outlier_share": share})
        print(f"    {col:22s} {share:6.1%}")

    tests = {"group_differences": stat_rows, "chi_square": chi_rows,
             "correlations": corr_rows, "outliers": out_rows}
    with open(os.path.join(RESULTS_DIR, "statistical_tests.json"), "w") as f:
        json.dump(tests, f, indent=2)
    return tests


# ---------------------------------------------------------------------------
# 3-4. Models
# ---------------------------------------------------------------------------
def build_models():
    cat = OneHotEncoder(handle_unknown="ignore")
    pre_lr = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", cat, CATEGORICAL_FEATURES),
    ])
    pre_tree = ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return {
        "Logistic Regression (baseline)": Pipeline([
            ("pre", pre_lr),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("pre", pre_tree),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE,
                                           n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("pre", pre_tree),
            ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]),
    }


def evaluate(name, y_true, y_pred, y_proba):
    m = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }
    cm = confusion_matrix(y_true, y_pred)
    m["tn"], m["fp"], m["fn"], m["tp"] = [int(x) for x in cm.ravel()]
    return m, cm


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = load_data()
    run_eda(df)
    run_stats_tests(df)

    print("\n" + "=" * 70)
    print("3-4. MODELING: baseline vs ensemble models")
    print("=" * 70)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["late"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows (stratified)")

    results, curves, cms = [], {}, {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        m, cm = evaluate(name, y_test, pred, proba)
        results.append(m)
        curves[name] = roc_curve(y_test, proba)
        cms[name] = cm
        print(f"\n{name}:")
        print(f"  accuracy {m['accuracy']:.3f} | precision {m['precision']:.3f} | "
              f"recall {m['recall']:.3f} | F1 {m['f1']:.3f} | ROC-AUC {m['roc_auc']:.3f}")
        print(f"  confusion matrix: TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}")

    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)

    # ROC curves figure
    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr, _) in curves.items():
        auc = res_df.loc[res_df["model"] == name, "roc_auc"].iloc[0]
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves - order delay prediction (test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curves.svg"), dpi=130)
    plt.close()

    # Confusion matrix figure for the best model (highest ROC-AUC)
    best_name = res_df.sort_values("roc_auc", ascending=False)["model"].iloc[0]
    cm = cms[best_name]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["on-time", "late"]); ax.set_yticklabels(["on-time", "late"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix - {best_name}\n(threshold 0.50)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.svg"), dpi=130)
    plt.close()

    # ---------------------------------------------------------------
    # 5. Threshold analysis on the best model
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"5. THRESHOLD ANALYSIS ({best_name})")
    print("=" * 70)
    best_model = build_models()[best_name]
    best_model.fit(X_train, y_train)
    proba = best_model.predict_proba(X_test)[:, 1]

    sweep = []
    for thr in np.arange(0.10, 0.91, 0.05):
        p = (proba >= thr).astype(int)
        sweep.append({"threshold": round(float(thr), 2),
                      "precision": precision_score(y_test, p, zero_division=0),
                      "recall": recall_score(y_test, p),
                      "f1": f1_score(y_test, p)})
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(os.path.join(RESULTS_DIR, "threshold_sweep.csv"), index=False)
    print(sweep_df.round(3).to_string(index=False))

    # Best-F1 threshold, and a recall-oriented threshold:
    # catching a late order matters more than a false alarm, so we also report
    # the lowest threshold that keeps recall >= 0.75 with the best precision.
    best_f1_row = sweep_df.loc[sweep_df["f1"].idxmax()]
    candidates = sweep_df[sweep_df["recall"] >= 0.75]
    recall_row = candidates.loc[candidates["precision"].idxmax()]
    chosen = {
        "default_threshold": 0.5,
        "best_f1_threshold": float(best_f1_row["threshold"]),
        "best_f1": float(best_f1_row["f1"]),
        "recall_oriented_threshold": float(recall_row["threshold"]),
        "recall_oriented_precision": float(recall_row["precision"]),
        "recall_oriented_recall": float(recall_row["recall"]),
    }
    with open(os.path.join(RESULTS_DIR, "chosen_thresholds.json"), "w") as f:
        json.dump(chosen, f, indent=2)
    print(f"\nDefault 0.50 -> F1 {res_df.loc[res_df['model'] == best_name, 'f1'].iloc[0]:.3f}")
    print(f"Best-F1 threshold: {chosen['best_f1_threshold']:.2f} "
          f"(F1 {chosen['best_f1']:.3f})")
    print(f"Recall-oriented threshold: {chosen['recall_oriented_threshold']:.2f} "
          f"(recall {chosen['recall_oriented_recall']:.3f}, "
          f"precision {chosen['recall_oriented_precision']:.3f})")

    plt.figure(figsize=(7, 5))
    plt.plot(sweep_df["threshold"], sweep_df["precision"], marker="o", label="precision")
    plt.plot(sweep_df["threshold"], sweep_df["recall"], marker="s", label="recall")
    plt.plot(sweep_df["threshold"], sweep_df["f1"], marker="^", label="F1")
    plt.axvline(0.5, color="k", linestyle="--", alpha=0.4, label="default 0.50")
    plt.xlabel("Decision threshold")
    plt.ylabel("Score")
    plt.title(f"Threshold trade-off - {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "threshold_tradeoff.svg"), dpi=130)
    plt.close()

    print(f"\nAll outputs saved under {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
