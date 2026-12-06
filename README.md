# Census Income Prediction

A Streamlit dashboard for exploring the UCI Adult Census dataset and predicting
whether an adult's reported income is above or below $50,000 using a
Random Forest classifier.

## Setup

Use Python 3.10 or newer. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

The dataset is provided as `census.csv`. It is based on the UCI Machine
Learning Repository's [Adult dataset](https://archive.ics.uci.edu/dataset/2/adult).

## Train the model

```bash
python train_model.py
```

The trained model is included at `models/income_model.pkl`, so the dashboard
works immediately after installing dependencies. To retrain it with the
included dataset:

```bash
python train_model.py
```

The training script writes a compact model to `models/income_model.pkl`.

## Run the dashboard

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (usually <http://localhost:8501>).

## Notes and limitations

- The classifier uses age, education level, capital gains/losses, and hours
  worked per week. It does not use all available dataset columns.
- The reported test accuracy is a quick holdout estimate, not a guarantee of
  performance on new populations or later data.
- The dataset reflects historical US census records and may contain
  representation and measurement biases. Do not use this demo to make
  employment, lending, or other consequential decisions about individuals.
- Dataset source: UCI Machine Learning Repository, Adult dataset. Refer to the
  UCI page for dataset citation and usage information.
