from src.data_pipeline import (
    load_data,
    basic_info,
    check_missing,
    clean_data,
    save_data
)

from src.preprocessing import (
    load_processed_data,
    split_features_target,
    get_column_types,
    create_preprocessor,
    split_data,
    handle_imbalance
)

from src.model_training import (
    train_logistic,
    train_random_forest,
    evaluate_model,
    save_model
)

from src.evaluation import (
    print_classification_metrics,
    get_confusion_matrix,
    failure_analysis,
    error_pattern_analysis
)

from src.bias_detection import (
    create_bias_df,
    evaluate_bias,
    compare_groups,
    detect_bias
)

from src.advanced_metrics import (
    plot_roc_curve,
    plot_precision_recall
)

from src.explainability import (
    shap_summary,
    shap_local
)
import mlflow

mlflow.set_experiment("Titanic ML Project")

def main():
    # =========================
    # PHASE 2: DATA PIPELINE
    # =========================
    df = load_data("data/titanic.csv")

    basic_info(df)
    check_missing(df)

    df = clean_data(df)

    save_data(df, "data/processed.csv")

    # =========================
    # PHASE 3: PREPROCESSING
    # =========================
    df = load_processed_data("data/processed.csv")

    target = "Survived"

    X, y = split_features_target(df, target)

    num_cols, cat_cols = get_column_types(X)

    preprocessor = create_preprocessor(num_cols, cat_cols)

    X_train, X_test, y_train, y_test = split_data(X, y)

    X_train, y_train = handle_imbalance(X_train, y_train)

    # =========================
    # PHASE 4: MODEL TRAINING
    # =========================
    log_model = train_logistic(preprocessor, X_train, y_train)

    print("\nLogistic Regression Evaluation")
    log_acc, log_preds = evaluate_model(log_model, X_test, y_test)

    # =========================
    # PHASE 5: ADVANCED EVALUATION
    # =========================
    print("\nLOGISTIC REGRESSION METRICS")
    print_classification_metrics(y_test, log_preds)
    get_confusion_matrix(y_test, log_preds)

    fp, fn = failure_analysis(X_test, y_test, log_preds)
    error_pattern_analysis(fp, fn)

    # =========================
    # PHASE 6: BIAS DETECTION
    # =========================
    bias_df = create_bias_df(X_test, y_test, log_preds)

    evaluate_bias(bias_df, "Sex")
    compare_groups(bias_df, "Sex")
    detect_bias(bias_df, "Sex")

    # =========================
    # PHASE 7: ADVANCED METRICS
    # =========================
    plot_roc_curve(log_model, X_test, y_test)
    plot_precision_recall(log_model, X_test, y_test)

    # =========================
    # PHASE 8: EXPLAINABILITY
    # =========================
    shap_summary(log_model, X_train)
    shap_local(log_model, X_test)

    # =========================
    # SAVE MODEL
    # =========================
    save_model(log_model, "models/logistic_model.pkl")


if __name__ == "__main__":
    main()