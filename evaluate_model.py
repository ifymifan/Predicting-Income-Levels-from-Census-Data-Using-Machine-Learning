# src/evaluate_model.py

from data_preprocessing import preprocess_data

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

import joblib
import seaborn as sns
import matplotlib.pyplot as plt

df = preprocess_data()

X = df[
    [
        "age",
        "education_num",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
    ]
]

y = df['income']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = joblib.load(
    "models/income_model.pkl"
)

predictions = model.predict(
    X_test
)

print(
    classification_report(
        y_test,
        predictions
    )
)

print(
    "Accuracy:",
    accuracy_score(
        y_test,
        predictions
    )
)

matrix = confusion_matrix(
    y_test,
    predictions
)

sns.heatmap(
    matrix,
    annot=True,
    fmt='d'
)

plt.show()