import io
import os
import sqlite3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

FEATURE_COLS = [
    "tenure_months", "auto_pay", "monthly_charges", "total_spend",
    "support_tickets", "payment_delays", "usage_hours",
    "spend_per_month", "tickets_per_tenure",
    "contract_month_to_month", "contract_one_year",
]

SQL_QUERY = """
SELECT
    c.customer_id, c.tenure_months, c.contract_type, c.auto_pay,
    t.monthly_charges, t.total_spend, t.support_tickets,
    t.payment_delays, t.usage_hours, c.churn
FROM customers c
INNER JOIN transaction_summary t
    ON c.customer_id = t.customer_id
"""


def generate_in_memory_sql_dataset(n_customers: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    customer_ids = np.arange(1001, 1001 + n_customers)
    tenure_months = rng.integers(1, 73, size=n_customers)
    contract_type = rng.choice(["Month-to-month", "One year", "Two year"], size=n_customers, p=[0.55, 0.25, 0.20])
    monthly_charges = np.round(rng.uniform(25.0, 115.0, size=n_customers), 2)
    support_tickets = rng.poisson(1.4, size=n_customers)
    payment_delays = rng.poisson(0.7, size=n_customers)
    usage_hours = np.round(np.clip(rng.normal(38, 14, size=n_customers), 2, 100), 1)
    auto_pay = rng.choice([0, 1], size=n_customers, p=[0.45, 0.55])
    total_spend = np.round(tenure_months * monthly_charges * rng.uniform(0.92, 1.05, size=n_customers), 2)

    contract_risk = np.where(contract_type == "Month-to-month", 1.35, np.where(contract_type == "One year", -0.35, -1.25))
    logit = (
        -2.3
        + contract_risk
        - 0.042 * tenure_months
        + 0.024 * (monthly_charges - 60)
        + 0.62 * support_tickets
        + 0.78 * payment_delays
        - 0.032 * (usage_hours - 35)
        - 0.55 * auto_pay
        + rng.normal(0, 0.45, size=n_customers)
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (rng.uniform(0, 1, size=n_customers) < prob).astype(int)

    customers_df = pd.DataFrame({
        "customer_id": customer_ids,
        "tenure_months": tenure_months,
        "contract_type": contract_type,
        "auto_pay": auto_pay,
        "churn": churn,
    })
    tx_df = pd.DataFrame({
        "customer_id": customer_ids,
        "monthly_charges": monthly_charges,
        "total_spend": total_spend,
        "support_tickets": support_tickets,
        "payment_delays": payment_delays,
        "usage_hours": usage_hours,
    })

    conn = sqlite3.connect(":memory:")
    customers_df.to_sql("customers", conn, index=False, if_exists="replace")
    tx_df.to_sql("transaction_summary", conn, index=False, if_exists="replace")
    df = pd.read_sql_query(SQL_QUERY, conn)
    conn.close()
    return df


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    d["spend_per_month"] = (d["total_spend"] / np.maximum(d["tenure_months"], 1)).round(2)
    d["tickets_per_tenure"] = (d["support_tickets"] / np.maximum(d["tenure_months"], 1)).round(4)
    d["contract_month_to_month"] = (d["contract_type"] == "Month-to-month").astype(int)
    d["contract_one_year"] = (d["contract_type"] == "One year").astype(int)
    return d


@st.cache_data
def load_dataset() -> pd.DataFrame:
    if os.path.exists("data/churn_warehouse.db"):
        conn = sqlite3.connect("data/churn_warehouse.db")
        df = pd.read_sql_query(SQL_QUERY, conn)
        conn.close()
        return df
    if os.path.exists("data/customer_churn.csv"):
        return pd.read_csv("data/customer_churn.csv")
    return generate_in_memory_sql_dataset()


@st.cache_resource
def train_models():
    df = load_dataset()
    df_prep = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        df_prep[FEATURE_COLS], df_prep["churn"], test_size=0.2, stratify=df_prep["churn"], random_state=42
    )
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    models = {
        "XGBoost": XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.85, eval_metric="logloss", random_state=42
        ),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=15, random_state=42),
    }

    metrics = []
    probs_map = {}
    for name, clf in models.items():
        clf.fit(X_train_res, y_train_res)
        probs = clf.predict_proba(X_test)[:, 1]
        probs_map[name] = probs
        preds = (probs >= 0.5).astype(int)
        metrics.append({
            "Model": name,
            "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
            "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
            "F1-Score": round(f1_score(y_test, preds, zero_division=0), 4),
        })

    benchmark_df = pd.DataFrame(metrics).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    return models, benchmark_df, X_test, y_test, probs_map


st.set_page_config(page_title="Customer Churn Analytics Engine", layout="wide")
st.title("Customer Churn & Classification Analytics Engine")
st.markdown(
    "SQL-backed churn classification platform with **SMOTE resampling**, **XGBoost**, dynamic probability threshold tuning, and batch CSV inference."
)

models, benchmark_df, X_test, y_test, probs_map = train_models()

st.sidebar.header("Model & Threshold Controls")
selected_model_name = st.sidebar.selectbox("Select Model", list(models.keys()), index=0)
threshold = st.sidebar.slider("Churn Probability Threshold", 0.10, 0.90, 0.50, 0.05)

active_model = models[selected_model_name]
active_probs = probs_map[selected_model_name]
active_preds = (active_probs >= threshold).astype(int)

tab1, tab2, tab3 = st.tabs(["Threshold & Diagnostics", "Single Customer Simulator", "Batch CSV Inference"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", f"{roc_auc_score(y_test, active_probs):.4f}")
    c2.metric("Precision", f"{precision_score(y_test, active_preds, zero_division=0):.2%}")
    c3.metric("Recall", f"{recall_score(y_test, active_preds, zero_division=0):.2%}")
    c4.metric("Flagged High-Risk", f"{int(active_preds.sum())} / {len(active_preds)}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("ROC Curve Comparison")
        fig_roc, ax_roc = plt.subplots(figsize=(6, 4))
        for name, probs in probs_map.items():
            fpr, tpr, _ = roc_curve(y_test, probs)
            ax_roc.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={roc_auc_score(y_test, probs):.3f})")
        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.grid(alpha=0.3)
        ax_roc.legend(loc="lower right")
        st.pyplot(fig_roc)

    with col_right:
        st.subheader("XGBoost Feature Importances")
        fig_imp, ax_imp = plt.subplots(figsize=(6, 4))
        imp = pd.Series(models["XGBoost"].feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
        imp.plot(kind="barh", ax=ax_imp, color="#1f77b4")
        ax_imp.set_xlabel("Importance Score")
        ax_imp.grid(alpha=0.3, axis="x")
        st.pyplot(fig_imp)

    st.subheader(f"Confusion Matrix at Threshold = {threshold:.2f}")
    cm = confusion_matrix(y_test, active_preds)
    cm_df = pd.DataFrame(cm, index=["Actual Retained", "Actual Churned"], columns=["Pred Retained", "Pred Churned"])
    st.dataframe(cm_df, use_container_width=True)

    st.subheader("Model Benchmark Summary (Default Threshold = 0.50)")
    st.dataframe(benchmark_df, use_container_width=True)

with tab2:
    st.subheader("Simulate Individual Customer Churn Risk")
    s1, s2, s3 = st.columns(3)
    with s1:
        tenure = st.slider("Tenure (Months)", 1, 72, 12)
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        auto_pay = st.selectbox("Auto-Pay Enabled", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    with s2:
        monthly_charges = st.slider("Monthly Charges ($)", 25.0, 115.0, 75.0)
        total_spend = st.number_input("Total Spend ($)", min_value=25.0, max_value=10000.0, value=float(tenure * monthly_charges))
        usage_hours = st.slider("Monthly Usage Hours", 2.0, 100.0, 28.0)
    with s3:
        support_tickets = st.slider("Support Tickets (Last 6M)", 0, 8, 2)
        payment_delays = st.slider("Payment Delays", 0, 6, 1)

    sim_row = pd.DataFrame([{
        "tenure_months": tenure,
        "contract_type": contract,
        "auto_pay": auto_pay,
        "monthly_charges": monthly_charges,
        "total_spend": total_spend,
        "support_tickets": support_tickets,
        "payment_delays": payment_delays,
        "usage_hours": usage_hours,
    }])
    sim_feat = prepare_features(sim_row)[FEATURE_COLS]
    churn_prob = float(active_model.predict_proba(sim_feat)[0, 1])
    risk_label = "High Risk" if churn_prob >= threshold else "Low Risk"

    m1, m2 = st.columns(2)
    m1.metric("Predicted Churn Probability", f"{churn_prob:.1%}")
    m2.metric("Classification Decision", risk_label)

with tab3:
    st.subheader("Batch CSV Churn Scoring")
    uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
    else:
        st.info("Showing sample batch scoring on the bundled SQL dataset.")
        batch_df = load_dataset().head(100)

    req_cols = {"tenure_months", "contract_type", "auto_pay", "monthly_charges", "total_spend", "support_tickets", "payment_delays", "usage_hours"}
    if not req_cols.issubset(batch_df.columns):
        st.error(f"CSV must contain columns: {sorted(req_cols)}")
    else:
        batch_feat = prepare_features(batch_df)
        batch_df["Churn_Probability"] = active_model.predict_proba(batch_feat[FEATURE_COLS])[:, 1].round(4)
        batch_df["Risk_Flag"] = np.where(batch_df["Churn_Probability"] >= threshold, "High Risk", "Low Risk")
        st.dataframe(batch_df.head(25), use_container_width=True)

        csv_buf = io.StringIO()
        batch_df.to_csv(csv_buf, index=False)
        st.download_button(
            "Download Scored Predictions (CSV)",
            data=csv_buf.getvalue(),
            file_name="scored_customer_churn.csv",
            mime="text/csv",
        )
