import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)


# =========================
# CLASSIFICATION REPORT
# =========================
def print_classification_metrics(y_test, preds):
    print("\n================ CLASSIFICATION REPORT ================")
    print(classification_report(y_test, preds))

    print("Precision:", precision_score(y_test, preds))
    print("Recall:", recall_score(y_test, preds))
    print("F1 Score:", f1_score(y_test, preds))


# =========================
# CONFUSION MATRIX
# =========================
def get_confusion_matrix(y_test, preds):
    cm = confusion_matrix(y_test, preds)

    print("\n================ CONFUSION MATRIX ================")
    print(cm)

    return cm


# =========================
# FAILURE ANALYSIS
# =========================
def failure_analysis(X_test, y_test, preds):
    df = X_test.copy()

    df["Actual"] = y_test.values
    df["Predicted"] = preds

    # False Positives (Pred=1 but Actual=0)
    false_positive = df[(df["Predicted"] == 1) & (df["Actual"] == 0)]

    # False Negatives (Pred=0 but Actual=1)
    false_negative = df[(df["Predicted"] == 0) & (df["Actual"] == 1)]

    print("\n False Positives Count:", len(false_positive))
    print(" False Negatives Count:", len(false_negative))

    return false_positive, false_negative


# =========================
# ERROR PATTERN ANALYSIS
# =========================
def error_pattern_analysis(false_positive, false_negative):
    print("\n ERROR PATTERN ANALYSIS")

    if not false_positive.empty:
        print("\n False Positive Pattern (mean values):")
        print(false_positive.describe())

    if not false_negative.empty:
        print("\n False Negative Pattern (mean values):")
        print(false_negative.describe())