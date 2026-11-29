# Live Demo
https://customer-churn-analytics-uotajat8sh5wbs9abqpngn.streamlit.app/
# Customer Churn & Classification Analytics Engine

End-to-end customer churn prediction pipeline featuring SQL relational data extraction, SMOTE resampling for class imbalance, multi-model benchmarking (Logistic Regression, Decision Tree, XGBoost), and a live Streamlit monitoring dashboard.

## Project Structure
```text
customer-churn-analytics/
├── data/
│   ├── churn_warehouse.db        # Relational SQLite database (customers + transaction_summary)
│   └── customer_churn.csv        # Exported SQL join dataset (3,000 customers)
├── notebooks/
│   └── eda_and_training.ipynb    # Executed notebook with EDA, SMOTE, ROC & Feature Importance
├── app.py                        # Self-contained Streamlit app (auto-trains & caches)
├── requirements.txt
└── README.md
```

## Model Benchmark Results (Held-Out Test Set)

| Model | ROC-AUC | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8515 | 0.4975 | 0.7279 | 0.5910 |
| XGBoost | 0.8340 | 0.5537 | 0.4926 | 0.5214 |
| Decision Tree | 0.7592 | 0.4286 | 0.5735 | 0.4906 |

## Key Engineering Highlights
- **SQL Data Extraction:** Joins `customers` and `transaction_summary` tables from a relational SQLite warehouse.
- **Leakage-Free Class Balancing:** Applies **SMOTE** strictly on the training fold after stratified train/test splitting.
- **Interactive Monitoring UI:** Includes dynamic probability threshold sliders, live confusion matrix updates, feature importance charts, single-customer risk simulation, and batch CSV scoring.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
