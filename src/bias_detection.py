import pandas as pd
from sklearn.metrics import accuracy_score


# =========================
# ADD PREDICTIONS TO DATA
# =========================
def create_bias_df(X_test, y_test, preds):
    df = X_test.copy()

    df["Actual"] = y_test.values
    df["Predicted"] = preds

    print("Bias DataFrame Created")
    return df


# =========================
# CHECK BIAS BY GROUP
# =========================
def evaluate_bias(df, group_col):
    print(f"\nBIAS ANALYSIS FOR: {group_col}")

    groups = df[group_col].unique()

    for group in groups:
        group_df = df[df[group_col] == group]

        acc = accuracy_score(group_df["Actual"], group_df["Predicted"])

        print(f"Group: {group} - Accuracy: {acc:.4f}")


# =========================
# COMPARE GROUP PERFORMANCE
# =========================
def compare_groups(df, group_col):
    print(f"\nGROUP COMPARISON: {group_col}")

    result = df.groupby(group_col).apply(
        lambda x: accuracy_score(x["Actual"], x["Predicted"])
    )

    print(result)


# =========================
# DETECT BIAS (SIMPLE RULE)
# =========================
def detect_bias(df, group_col, threshold=0.1):
    print(f"\nBIAS DETECTION FOR: {group_col}")

    result = df.groupby(group_col).apply(
        lambda x: accuracy_score(x["Actual"], x["Predicted"])
    )

    max_acc = result.max()
    min_acc = result.min()

    diff = max_acc - min_acc

    print("Accuracy Difference:", diff)

    if diff > threshold:
        print("Bias Detected!")
    else:
        print("No Significant Bias")