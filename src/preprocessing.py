import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

def load_data(path):
    return pd.read_csv(path)

def preprocess_data(df):
    # Drop irrelevant columns if they exist
    drop_cols = ["nameOrig", "nameDest"]
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    # One-hot encode 'type' column (CASH_OUT, TRANSFER, etc.)
    if "type" in df.columns:
        df = pd.get_dummies(df, columns=["type"])

    # Handle missing values
    df = df.fillna(0)

    return df

def split_and_balance(df, target_column="isFraud"):
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Combine for balancing
    train_df = pd.concat([X_train, y_train], axis=1)

    majority = train_df[train_df[target_column] == 0]
    minority = train_df[train_df[target_column] == 1]

    # Oversample fraud cases
    minority_upsampled = resample(
        minority,
        replace=True,
        n_samples=len(majority),
        random_state=42
    )

    balanced = pd.concat([majority, minority_upsampled])

    X_train = balanced.drop(columns=[target_column])
    y_train = balanced[target_column]

    return X_train, X_test, y_train, y_test