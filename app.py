# dashboard/app.py

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

from data_preprocessing import find_dataset

st.set_page_config(
    page_title="Income Predictor",
    layout="wide"
)

df = pd.read_csv(find_dataset())

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "income_model.pkl"
model = joblib.load(MODEL_PATH) if MODEL_PATH.is_file() else None

st.title(
    "Census Income Prediction Dashboard"
)

tab1, tab2 = st.tabs(
    ["Data Analysis",
     "Prediction"]
)

# -------------------
# DATA ANALYSIS TAB
# -------------------

with tab1:

    st.header(
        "Dataset Overview"
    )

    st.dataframe(
        df.head()
    )

    if "income" in df.columns:
        income_chart = px.histogram(df, x="income", color="income")
        st.plotly_chart(income_chart)

        if "age" in df.columns:
            age_chart = px.histogram(df, x="age")
            st.plotly_chart(age_chart)
    else:
        numeric_columns = df.select_dtypes(
            include=["number"]
        ).columns

        if "state" in df.columns:
            st.subheader("State Overview")

        if len(numeric_columns):
            chart_column = numeric_columns[0]
            state_column = "state" if "state" in df.columns else df.columns[0]
            chart = px.bar(
                df,
                x=state_column,
                y=chart_column,
                title=f"{chart_column} by {state_column}",
            )
            st.plotly_chart(chart)

# -------------------
# PREDICTION TAB
# -------------------

with tab2:

    st.header(
        "Income Prediction"
    )

    if model is None:
        st.warning(
            "No trained income model is available. "
            "Train a model and save it as models/income_model.pkl."
        )
    else:
        age = st.slider("Age", 18, 80, 35)
        hours = st.slider("Hours Per Week", 1, 100, 40)
        education_num = st.slider("Education Number", 1, 16, 10)
        capital_gain = st.number_input("Capital Gain", 0)
        capital_loss = st.number_input("Capital Loss", 0)

        if st.button("Predict"):
            input_data = pd.DataFrame({
                "age": [age],
                "education_num": [education_num],
                "capital_gain": [capital_gain],
                "capital_loss": [capital_loss],
                "hours_per_week": [hours],
            })

            prediction = model.predict(input_data)

            if prediction[0] == 1:
                st.success("Likely Income > $50K")
            else:
                st.warning("Likely Income <= $50K")