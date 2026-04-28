import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import plotly.express as px

st.set_page_config(page_title="Customer Segmentation App", layout="wide")

st.title("Customer Segmentation with K-Means")
st.markdown(
    "This app loads customer data, shows an elbow chart for selecting the number of clusters, "
    "and displays the resulting segmentation for `SPEND` vs `INCOME`."
)

@st.cache_data
def load_data():
    return pd.read_csv("006 Customer-Segmentation-201222-130302.csv")

try:
    cr = load_data()
except FileNotFoundError:
    st.error("Could not find '006 Customer-Segmentation-201222-130302.csv'. Please add it to the app folder.")
    st.stop()

st.subheader("Dataset Preview")
st.write(cr.head())

numeric_cols = cr.select_dtypes(include=[np.number]).columns.tolist()
if "SPEND" not in numeric_cols or "INCOME" not in numeric_cols:
    st.error("The dataset must contain numeric columns named 'SPEND' and 'INCOME'.")
    st.stop()

st.sidebar.header("K-Means Settings")
n_clusters = st.sidebar.slider("Number of clusters", min_value=2, max_value=10, value=3)

X = cr[["SPEND", "INCOME"]]

st.subheader("Elbow Method: Sum of Squared Errors")

sse = []
cluster_range = range(1, 11)
for k in cluster_range:
    model = KMeans(n_clusters=k, random_state=42, n_init="auto")
    model.fit(X)
    sse.append(model.inertia_)

fig_elbow, ax = plt.subplots(figsize=(8, 4))
ax.plot(cluster_range, sse, marker="o")
ax.set_xlabel("Number of clusters")
ax.set_ylabel("Sum of squared error (SSE)")
ax.set_title("Elbow Chart for K-Means")
ax.grid(True, linestyle="--", alpha=0.7)
st.pyplot(fig_elbow)

st.markdown(
    "Use the elbow chart to select a good number of clusters. The slider above controls the number of clusters used "
    "for the final segmentation."
)

st.subheader("Clustered Customer Segments")

model_final = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
model_final.fit(X)
cr["Cluster"] = model_final.labels_

fig_scatter = px.scatter(
    cr,
    x="SPEND",
    y="INCOME",
    color="Cluster",
    title="Customer Segments (K-Means Clustering)",
    labels={"SPEND": "Spend", "INCOME": "Income"},
    hover_data=["SPEND", "INCOME"],
)
fig_scatter.update_layout(hovermode="closest")
st.plotly_chart(fig_scatter, use_container_width=True)

st.subheader("Cluster Counts")
st.write(cr["Cluster"].value_counts().sort_index())

st.subheader("Segmented Data Preview")
st.write(cr.head())
