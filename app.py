import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBClassifier

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

st.title("Online Fraud Detection Dashboard Using XGBoost")


# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("data/onlinefraud.csv")
    return df

df = load_data()


# =========================
# PREPROCESS (light version for dashboard)
# =========================
df_clean = df.copy()

if "type" in df_clean.columns:
    df_clean["type"] = df_clean["type"].astype(str)


# =========================
# SIDEBAR FILTERS
# =========================
st.sidebar.header("🔎 Filters")

amount_min, amount_max = st.sidebar.slider(
    "Transaction Amount Range",
    float(df_clean["amount"].min()),
    float(df_clean["amount"].max()),
    (0.0, float(df_clean["amount"].max()))
)

fraud_filter = st.sidebar.selectbox(
    "Fraud Filter",
    ["All", "Fraud Only", "Non-Fraud Only"]
)

type_filter = st.sidebar.multiselect(
    "Transaction Type",
    options=df_clean["type"].unique(),
    default=df_clean["type"].unique()
)


# =========================
# APPLY FILTERS
# =========================
filtered_df = df_clean[
    (df_clean["amount"] >= amount_min) &
    (df_clean["amount"] <= amount_max) &
    (df_clean["type"].isin(type_filter))
]

if fraud_filter == "Fraud Only":
    filtered_df = filtered_df[filtered_df["isFraud"] == 1]
elif fraud_filter == "Non-Fraud Only":
    filtered_df = filtered_df[filtered_df["isFraud"] == 0]


# =========================
# METRICS
# =========================
col1, col2, col3 = st.columns(3)

col1.metric("Total Transactions", len(filtered_df))
col2.metric("Fraud Cases", int(filtered_df["isFraud"].sum()))
col3.metric("Fraud Rate %", round(filtered_df["isFraud"].mean() * 100, 2))


# =========================
# CHARTS
# =========================
st.subheader("Data Insights")

colA, colB = st.columns(2)

with colA:
    fig1, ax1 = plt.subplots()
    sns.countplot(data=filtered_df, x="type", ax=ax1)
    plt.xticks(rotation=45)
    ax1.set_title("Transaction Types")
    st.pyplot(fig1)

with colB:
    fig2, ax2 = plt.subplots()
    sns.histplot(filtered_df["amount"], bins=50, kde=True, ax=ax2)
    ax2.set_title("Transaction Amount Distribution")
    st.pyplot(fig2)


# Fraud distribution
st.subheader("Fraud Distribution")

fig3, ax3 = plt.subplots()
sns.countplot(x="isFraud", data=filtered_df, ax=ax3)
ax3.set_title("Fraud vs Non-Fraud")
st.pyplot(fig3)


# =========================
# MODEL LOAD
# =========================
st.subheader("Fraud Prediction")

model = XGBClassifier()
model.load_model("outputs/xgboost_model.json")


# =========================
# USER INPUT PREDICTION
# =========================
st.markdown("### Enter Transaction Details")

amount = st.number_input("Amount", value=1000.0)

oldbalanceOrg = st.number_input("Old Balance (Origin)", value=5000.0)
newbalanceOrig = st.number_input("New Balance (Origin)", value=4000.0)

oldbalanceDest = st.number_input("Old Balance (Destination)", value=0.0)
newbalanceDest = st.number_input("New Balance (Destination)", value=0.0)

if st.button("Predict Fraud Risk"):

    input_data = np.array([[amount, oldbalanceOrg, newbalanceOrig,
                            oldbalanceDest, newbalanceDest]])

    prob = model.predict_proba(input_data)[0][1]

    st.metric("Fraud Probability", f"{prob:.4f}")

    if prob > 0.5:
        st.error("HIGH FRAUD RISK")
    else:
        st.success("Low Risk Transaction")


# =========================
# RAW DATA VIEW
# =========================
st.subheader("Filtered Data Preview")
st.dataframe(filtered_df.head(100))