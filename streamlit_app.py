import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")
st.title("LSTM-based Anomaly Detection Dashboard")

df = pd.read_csv("anomaly_results.csv")

engine_id = st.sidebar.selectbox(
    "Select Engine ID",
    sorted(df["engine_id"].unique())
)

engine_df = df[df["engine_id"] == engine_id]

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(engine_df["cycle"], engine_df["anomaly_score"], label="Anomaly Score")
ax.axhline(engine_df["threshold"].iloc[0], color="black", linestyle="--", label="Threshold")

anomalies = engine_df[engine_df["anomaly"] == 1]
ax.scatter(anomalies["cycle"], anomalies["anomaly_score"], color="red", label="Anomaly")

ax.set_xlabel("Cycle")
ax.set_ylabel("Reconstruction Error")
ax.legend()

st.pyplot(fig)

st.write("Total cycles:", len(engine_df))
st.write("Detected anomalies:", engine_df["anomaly"].sum())
