import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import plotly.express as px

# Page Config
st.set_page_config(
    page_title="Customer Segmentation",
    layout="wide"
)

st.title("🧠 Customer Segmentation Dashboard")

# Load sample CSV directly
st.info("📁 Loading sample customer_data.csv")

df = pd.read_csv("customer_data.csv")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()
st.write("Detected columns:", list(df.columns))

# Normalize common date column names to OrderDate
normalized_cols = {
    col.lower().replace(" ", ""): col
    for col in df.columns
}

if "orderdate" in normalized_cols:
    original_col = normalized_cols["orderdate"]
    if original_col != "OrderDate":
        df.rename(columns={original_col: "OrderDate"}, inplace=True)

# Convert OrderDate to datetime if present
if "OrderDate" in df.columns:
    df["OrderDate"] = pd.to_datetime(df["OrderDate"], errors="coerce")

st.subheader("📋 Dataset Preview")
st.dataframe(df.head())

required_columns = ["Age", "AnnualIncome", "SpendingScore"]
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    st.error(
        "Dataset is missing required columns: "
        + ", ".join(missing_columns)
        + ". Expected columns: "
        + ", ".join(required_columns)
        + "."
    )
else:
    # Features
    features = required_columns

    X = df[features]

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # KMeans
    kmeans = KMeans(
        n_clusters=4,
        random_state=42
    )

    df["Cluster"] = kmeans.fit_predict(X_scaled)

    # Scatter Plot
    st.subheader("📊 Customer Segments")

    hover_data = ["Age"]
    if "CustomerID" in df.columns:
        hover_data.insert(0, "CustomerID")

    fig = px.scatter(
        df,
        x="AnnualIncome",
        y="SpendingScore",
        color=df["Cluster"].astype(str),
        hover_data=hover_data,
        title="Customer Segmentation"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Cluster Summary
    st.subheader("📈 Cluster Summary")

    summary = df.groupby("Cluster")[features].mean()

    st.dataframe(summary)

    # Insights
    st.subheader("💡 Insights")

    for cluster in sorted(df["Cluster"].unique()):

        cluster_data = df[df["Cluster"] == cluster]

        avg_income = cluster_data["AnnualIncome"].mean()
        avg_spending = cluster_data["SpendingScore"].mean()

        st.write(f"### Cluster {cluster}")
        st.write(f"Average Income: {avg_income:.2f}")
        st.write(f"Average Spending Score: {avg_spending:.2f}")
