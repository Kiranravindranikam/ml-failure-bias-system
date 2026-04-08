import joblib
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# =========================
# TRAIN LOGISTIC REGRESSION
# =========================
def train_logistic(preprocessor, X_train, y_train):
    with mlflow.start_run(run_name="Logistic Regression"):

        model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000))
        ])

        model.fit(X_train, y_train)

        mlflow.log_param("model", "LogisticRegression")

        print(" Logistic Regression Trained")
        return model


# =========================
# TRAIN RANDOM FOREST
# =========================
def train_random_forest(preprocessor, X_train, y_train):
    with mlflow.start_run(run_name="Random Forest"):

        model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier())
        ])

        model.fit(X_train, y_train)

        mlflow.log_param("model", "RandomForest")

        print("Random Forest Trained")
        return model


# =========================
# EVALUATE MODEL
# =========================
def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)

    mlflow.log_metric("accuracy", acc)

    print(f" Accuracy: {acc:.4f}")
    return acc, preds


# =========================
# SAVE MODEL
# =========================
def save_model(model, path):
    joblib.dump(model, path)

    mlflow.sklearn.log_model(model, "model")

    print(f" Model Saved at {path}")