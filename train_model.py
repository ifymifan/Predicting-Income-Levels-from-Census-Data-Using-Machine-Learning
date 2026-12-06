# src/train_model.py

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from data_preprocessing import preprocess_data


FEATURE_COLUMNS = [
    "age",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]
PROJECT_ROOT = Path(__file__).resolve().parent


def main():
    df = preprocess_data()

    missing = {"income", *FEATURE_COLUMNS}.difference(df.columns)
    if missing:
        raise ValueError(
            "The dataset is missing required columns: "
            + ", ".join(sorted(missing))
        )

    X = df[FEATURE_COLUMNS]
    y = df["income"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "income_model.pkl")

    print(f"Model saved to {models_dir / 'income_model.pkl'}")
    print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")


if __name__ == "__main__":
    main()
