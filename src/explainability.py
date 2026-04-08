import shap


# =========================
# SHAP GLOBAL EXPLANATION
# =========================
def shap_summary(model, X_train):
    print("\nSHAP Summary Plot")

    # Transform data using preprocessor
    X_transformed = model.named_steps["preprocessor"].transform(X_train)

    # Use LinearExplainer for Logistic Regression
    explainer = shap.LinearExplainer(
        model.named_steps["classifier"],
        X_transformed
    )

    shap_values = explainer(X_transformed)

    shap.summary_plot(shap_values, X_transformed)


# =========================
# SHAP LOCAL EXPLANATION
# =========================
def shap_local(model, X_test):
    print("\n SHAP Local Explanation")

    X_transformed = model.named_steps["preprocessor"].transform(X_test)

    explainer = shap.LinearExplainer(
        model.named_steps["classifier"],
        X_transformed
    )

    shap_values = explainer(X_transformed)

    # Explain first prediction
    shap.plots.waterfall(shap_values[0])