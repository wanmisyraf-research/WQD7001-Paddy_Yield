# WQD7001 - Group Assignment: Paddy Yield Prediction

**Live App:** [paddy-yield.streamlit.app](https://paddy-yield.streamlit.app/)

This is the code repository used for publishing the web application via **Streamlit Community Cloud**.

## Repository Contents

1. **`app.py`** — Main Python script that defines the front-end design of the app, including widget logic, user interface, and yield-per-hectare calculations.
2. **`best_model.pkl`** — Saved trained model used for generating predictions.
3. **`model_metadata.json`** — Metadata containing details about the input variables and model configuration.
4. **`paddydataset_cleaned.csv`** — Cleaned dataset used for training and evaluation.
5. **`requirements.txt`** — Python dependencies required to run the application.

## Model Information

- **Algorithm:** Random Forest
- **Target Variable:** Paddy yield (in Kg)
- **Random Seed:** `42`

### Test Performance

| Metric | Value |
| **R²** | 0.9903 |
| **RMSE** | 911.995 |
| **MAE** | 658.469 |
