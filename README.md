# Agricultural Commodity Farmgate Price Dashboard

Streamlit prototype for historical farmgate price pattern analysis in Agusan del Sur.

## Required repository layout

Keep `app.py` and `requirements.txt` in the repository root. The app automatically checks for the dataset in either of these locations:

- `farmgate_prices_raw.csv` (repository root) — this matches the current GitHub repository screenshot.
- `data/farmgate_prices_raw.csv` (inside a `data` folder).

The PSA CSV is semicolon-separated and contains a title row and blank row before its header; the app handles that format.

## Six modules

1. Data Exploration
2. Data Mining Analysis (K-Means and Isolation Forest exploratory analysis)
3. Interactive Visualization
4. Interpretation and Insights
5. Decision Support
6. Reporting

## Streamlit Community Cloud

- Main file path: `app.py`
- Python dependencies: `requirements.txt`

Do not rename the dataset. Its exact filename must be `farmgate_prices_raw.csv`.
