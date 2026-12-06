# src/data_preprocessing.py

from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder


PROJECT_ROOT = Path(__file__).resolve().parent


def find_dataset() -> Path:
    for relative_path in (
        "census.csv",
        "census.csv.csv",
        "data/census.csv",
        "data/census.csv.csv",
    ):
        path = PROJECT_ROOT / relative_path
        if path.is_file():
            return path

    raise FileNotFoundError(
        "Census dataset not found. Expected one of "
        "census.csv, census.csv.csv, data/census.csv, or data/census.csv.csv."
    )


def preprocess_data(data_path=None):
    source_path = Path(data_path) if data_path else find_dataset()
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path
    if not source_path.is_file():
        raise FileNotFoundError(f"Census dataset not found: {source_path}")

    df = pd.read_csv(source_path)
    df = df.dropna()

    encoders = {}
    categorical_columns = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for col in categorical_columns:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])
        encoders[col] = encoder

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(encoders, models_dir / "encoders.pkl")

    return df


if __name__ == "__main__":
    processed_df = preprocess_data()
    print(processed_df.head())