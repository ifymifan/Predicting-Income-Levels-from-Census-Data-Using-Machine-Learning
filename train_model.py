# src/train_model.py

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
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
        n_estimators=80,
        max_depth=14,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "income_model.pkl"
    joblib.dump(model, model_path, compress=3)

    print(f"Model saved to {model_path}")
    print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
    print(f"Holdout accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")


if __name__ == "__main__":
    main()
