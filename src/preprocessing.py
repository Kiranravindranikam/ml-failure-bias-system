import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler


# =========================
# LOAD PROCESSED DATA
# =========================
def load_processed_data(path):
    df = pd.read_csv(path)
    print(" Processed Data Loaded")
    return df


# =========================
# SPLIT FEATURES & TARGET
# =========================
def split_features_target(df, target_col):
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    print(" Features & Target Split Done")
    return X, y


# =========================
# IDENTIFY COLUMN TYPES
# =========================
def get_column_types(X):
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns
    cat_cols = X.select_dtypes(include=['object']).columns

    print("Numerical Columns:", list(num_cols))
    print("Categorical Columns:", list(cat_cols))

    return num_cols, cat_cols


# =========================
# CREATE PREPROCESSOR
# =========================
def create_preprocessor(num_cols, cat_cols):
    
    # Numerical Pipeline
    num_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    # Categorical Pipeline
    cat_pipeline = Pipeline(steps=[
        ("encoder", OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols)
        ]
    )

    print(" Preprocessor Created")
    return preprocessor


# =========================
# TRAIN TEST SPLIT
# =========================
def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Train-Test Split Done")
    return X_train, X_test, y_train, y_test


# =========================
# HANDLE IMBALANCE
# =========================
def handle_imbalance(X_train, y_train):
    ros = RandomOverSampler(random_state=42)

    X_resampled, y_resampled = ros.fit_resample(X_train, y_train)

    print(" Class Imbalance Handled (Oversampling)")
    return X_resampled, y_resampled