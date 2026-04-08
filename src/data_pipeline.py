import pandas as pd


# =========================
# LOAD DATA
# =========================
def load_data(path):
    df = pd.read_csv(path)
    print("Data Loaded Successfully")
    return df


# =========================
# BASIC INFO
# =========================
def basic_info(df):
    print("\n================ INFO ================")
    print(df.info())

    print("\n================ DESCRIBE ================")
    print(df.describe())


# =========================
# CHECK MISSING VALUES
# =========================
def check_missing(df):
    print("\n================ MISSING VALUES ================")
    print(df.isnull().sum())


# =========================
# CLEAN DATA
# =========================
def clean_data(df):
    print("\n Cleaning Started...")

    # DROP USELESS COLUMNS
    df = df.drop(columns=["Name", "Ticket", "Cabin", "PassengerId"])

    # Remove duplicates
    df = df.drop_duplicates()

    # Separate columns
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    cat_cols = df.select_dtypes(include=['object']).columns

    # Fill numeric missing values
    df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

    # Fill categorical missing values
    df[cat_cols] = df[cat_cols].fillna("Unknown")

    print(" Data Cleaned Successfully")
    return df

# =========================
# SAVE DATA
# =========================
def save_data(df, path):
    df.to_csv(path, index=False)
    print(f" Processed Data Saved at {path}")