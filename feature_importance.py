# src/feature_importance.py

from data_preprocessing import preprocess_data

import pandas as pd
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

model = joblib.load(
    "models/income_model.pkl"
)

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance":
    model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(
    importance.head(10)
)

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance.head(10)
)

plt.show()