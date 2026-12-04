import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import plotly.express as px

st.set_page_config(
    page_title="Agusan del Sur | Farmgate Price Dashboard",
    page_icon="🌾",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
CANDIDATE_FILES = [
    ROOT / "farmgate_prices_raw.csv",          # Current GitHub layout: CSV in repository root
    ROOT / "data" / "farmgate_prices_raw.csv"  # Alternative layout: CSV inside data folder
]

@st.cache_data(show_spinner="Loading and preparing the PSA dataset...")
def load_dataset():
    file_path = next((p for p in CANDIDATE_FILES if p.exists()), None)
    if file_path is None:
        expected = "\n".join(str(p.relative_to(ROOT)) for p in CANDIDATE_FILES)
        raise FileNotFoundError(
            "The dataset was not found. Place farmgate_prices_raw.csv in the repository root "
            "or inside the data folder. Checked:\n" + expected
        )

    # PSA export has a title row and a blank row before the actual column headings.
    df = pd.read_csv(file_path, sep=";", skiprows=2, dtype=str, engine="python")
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).str.contains(r"^Unnamed", case=False, na=False)]
    df = df.dropna(how="all")

    if "Commodity" not in df.columns or "Geolocation" not in df.columns:
        # Fallback for copies that do not contain the two introductory rows.
        df = pd.read_csv(file_path, sep=";", dtype=str, engine="python")
        df.columns = [str(c).strip().strip('"') for c in df.columns]
        df = df.loc[:, ~pd.Index(df.columns).str.contains(r"^Unnamed", case=False, na=False)]
        df = df.dropna(how="all")

    if "Commodity" not in df.columns or "Geolocation" not in df.columns:
        raise ValueError("The CSV was opened, but its expected Commodity and Geolocation columns were not found.")

    df["Commodity"] = df["Commodity"].astype(str).str.strip().str.strip('"')
    df["Geolocation"] = df["Geolocation"].astype(str).str.strip().str.strip('"')
    df = df[
        df["Commodity"].notna()
        & ~df["Commodity"].str.lower().isin(["", "nan", "commodity"])
    ].copy()

    month_cols = []
    for col in df.columns:
        if col in ("Commodity", "Geolocation"):
            continue
        parsed = pd.to_datetime(str(col).strip().strip('"'), format="%Y %B", errors="coerce")
        if pd.notna(parsed):
            month_cols.append((col, parsed))

    if not month_cols:
        raise ValueError("No monthly columns such as '2010 January' were detected in the CSV.")

    long_df = df.melt(
        id_vars=["Commodity", "Geolocation"],
        value_vars=[c for c, _ in month_cols],
        var_name="Month",
        value_name="Price"
    )
    month_lookup = {c: d for c, d in month_cols}
    long_df["Date"] = long_df["Month"].map(month_lookup)
    long_df["Price"] = (
        long_df["Price"].astype(str).str.strip().str.replace(",", "", regex=False)
        .replace({"..": np.nan, "...": np.nan, "": np.nan, "nan": np.nan, "-": np.nan})
    )
    long_df["Price"] = pd.to_numeric(long_df["Price"], errors="coerce")
    long_df = long_df.dropna(subset=["Date"])
    long_df = long_df[long_df["Geolocation"].str.contains("Agusan del Sur", case=False, na=False)]
    return long_df.sort_values(["Commodity", "Date"]), file_path.name

def get_summary(data):
    return (data.dropna(subset=["Price"])
            .groupby("Commodity")["Price"]
            .agg(Observations="count", Mean="mean", Median="median",
                 Minimum="min", Maximum="max", Std_Dev="std")
            .reset_index())

st.title("🌾 Agricultural Commodity Farmgate Price Dashboard")
st.caption("Historical farmgate price pattern analysis for Agusan del Sur | PSA OpenSTAT dataset")

try:
    data, source_name = load_dataset()
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.info("Expected file: farmgate_prices_raw.csv (either beside app.py or inside the data folder).")
    st.stop()

available = data.dropna(subset=["Price"]).copy()
summary = get_summary(data)
if available.empty:
    st.warning("The dataset loaded, but no numeric price observations were found for Agusan del Sur.")
    st.stop()

with st.sidebar:
    st.header("Dashboard Navigation")
    module = st.radio(
        "Select Module",
        [
            "1. Data Exploration",
            "2. Data Mining Analysis",
            "3. Interactive Visualization",
            "4. Interpretation and Insights",
            "5. Decision Support",
            "6. Reporting"
        ]
    )
    st.divider()
    st.caption(f"Dataset: {source_name}")
    commodities = sorted(available["Commodity"].dropna().unique().tolist())
    selected = st.multiselect("Filter commodities", commodities, default=commodities)
    date_min, date_max = available["Date"].min().date(), available["Date"].max().date()
    date_range = st.date_input("Date range", value=(date_min, date_max), min_value=date_min, max_value=date_max)

filtered = available[available["Commodity"].isin(selected)].copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    filtered = filtered[
        (filtered["Date"].dt.date >= date_range[0]) &
        (filtered["Date"].dt.date <= date_range[1])
    ]

if filtered.empty:
    st.warning("No records match the selected filters. Choose another commodity or date range.")
    st.stop()

# Module 1
if module == "1. Data Exploration":
    st.header("1. Data Exploration")
    st.write("Explore the PSA farmgate price records, data coverage, and descriptive statistics.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Commodities in view", filtered["Commodity"].nunique())
    c2.metric("Available price records", f"{len(filtered):,}")
    c3.metric("Average farmgate price", f"{filtered['Price'].mean():,.2f}")
    c4.metric("Date coverage", f"{filtered['Date'].min():%b %Y} – {filtered['Date'].max():%b %Y}")
    st.subheader("Commodity Summary")
    st.dataframe(get_summary(filtered).round(2), use_container_width=True)
    st.subheader("Monthly Records")
    st.dataframe(filtered[["Commodity", "Geolocation", "Date", "Price"]].sort_values("Date", ascending=False),
                 use_container_width=True)
    st.download_button("Download filtered records (CSV)",
        filtered[["Commodity", "Geolocation", "Date", "Price"]].to_csv(index=False).encode("utf-8"),
        "filtered_farmgate_prices.csv", "text/csv")

# Module 2
elif module == "2. Data Mining Analysis":
    st.header("2. Data Mining Analysis")
    st.write("Exploratory application of K-Means clustering and Isolation Forest anomaly detection.")
    st.subheader("K-Means Commodity Clustering")
    features = get_summary(filtered).fillna(0)
    if len(features) >= 2:
        numeric = features[["Mean", "Std_Dev", "Minimum", "Maximum", "Observations"]].replace([np.inf, -np.inf], 0)
        k = st.slider("Number of clusters", 2, min(5, len(features)), min(3, len(features)))
        scaled = StandardScaler().fit_transform(numeric)
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(scaled)
        features["Cluster"] = labels.astype(str)
        fig = px.scatter(features, x="Mean", y="Std_Dev", color="Cluster", size="Observations",
                         hover_name="Commodity", title="Commodity Clusters by Average Price and Variability")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(features.round(2), use_container_width=True)
    else:
        st.info("At least two commodities with available observations are needed for clustering.")

    st.subheader("Isolation Forest: Unusual Monthly Price Observations")
    anomaly_data = filtered.sort_values(["Commodity", "Date"]).copy()
    anomaly_data["Monthly_Change_Pct"] = anomaly_data.groupby("Commodity")["Price"].pct_change() * 100
    anomaly_data = anomaly_data.dropna(subset=["Monthly_Change_Pct"])
    if len(anomaly_data) >= 10:
        model_features = anomaly_data[["Price", "Monthly_Change_Pct"]].replace([np.inf, -np.inf], np.nan).dropna()
        anomaly_data = anomaly_data.loc[model_features.index].copy()
        contamination = st.slider("Expected proportion of unusual observations", 0.01, 0.20, 0.05, 0.01)
        detector = IsolationForest(contamination=contamination, random_state=42)
        anomaly_data["Detection"] = detector.fit_predict(model_features)
        anomaly_data["Result"] = np.where(anomaly_data["Detection"] == -1, "Potential anomaly", "Typical observation")
        fig = px.scatter(anomaly_data, x="Date", y="Price", color="Result", hover_name="Commodity",
                         hover_data=["Monthly_Change_Pct"], title="Potentially Unusual Price Observations")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Anomaly flags are statistical signals for review, not proof of an error or market event.")
        st.dataframe(anomaly_data[["Commodity", "Date", "Price", "Monthly_Change_Pct", "Result"]],
                     use_container_width=True)
    else:
        st.info("Not enough consecutive monthly observations to run the anomaly detection on the current filter.")

# Module 3
elif module == "3. Interactive Visualization":
    st.header("3. Interactive Visualization")
    st.subheader("Farmgate Price Trends")
    fig = px.line(filtered, x="Date", y="Price", color="Commodity", markers=True,
                  title="Monthly Farmgate Price Trends")
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        avg = filtered.groupby("Commodity", as_index=False)["Price"].mean().sort_values("Price", ascending=False)
        st.plotly_chart(px.bar(avg, x="Commodity", y="Price", title="Average Price by Commodity"), use_container_width=True)
    with c2:
        seasonal = filtered.assign(Calendar_Month=filtered["Date"].dt.month_name()).groupby(
            "Calendar_Month", as_index=False)["Price"].mean()
        order = ["January","February","March","April","May","June","July","August","September","October","November","December"]
        seasonal["Calendar_Month"] = pd.Categorical(seasonal["Calendar_Month"], categories=order, ordered=True)
        seasonal = seasonal.sort_values("Calendar_Month")
        st.plotly_chart(px.bar(seasonal, x="Calendar_Month", y="Price",
                               title="Average Price by Calendar Month"), use_container_width=True)

# Module 4
elif module == "4. Interpretation and Insights":
    st.header("4. Interpretation and Insights")
    st.write("The observations below summarize historical patterns in the selected data. They are descriptive and should be interpreted with local context.")
    rows = []
    for commodity, group in filtered.groupby("Commodity"):
        group = group.sort_values("Date")
        first, last = group.iloc[0]["Price"], group.iloc[-1]["Price"]
        mean = group["Price"].mean()
        cv = (group["Price"].std() / mean * 100) if mean else np.nan
        change = ((last - first) / first * 100) if first else np.nan
        rows.append({"Commodity": commodity, "First observed price": first, "Latest observed price": last,
                     "Change from first to latest (%)": change, "Average price": mean,
                     "Price variability (CV %)": cv, "Observations": len(group)})
    insights = pd.DataFrame(rows).sort_values("Observations", ascending=False)
    st.dataframe(insights.round(2), use_container_width=True)
    st.subheader("Quick Reading Guide")
    st.markdown("- A positive percentage change means the latest observed price is higher than the first observed price in the selected period.\n"
                "- A negative percentage change means it is lower.\n"
                "- A higher coefficient of variation (CV) indicates greater variability relative to the commodity's average price.\n"
                "- These measures describe the dataset and do not establish the cause of price changes.")

# Module 5
elif module == "5. Decision Support":
    st.header("5. Decision Support")
    st.write("A simple screening view to help users identify commodities that may deserve closer monitoring.")
    decision = get_summary(filtered)
    decision["CV (%)"] = np.where(decision["Mean"] != 0, decision["Std_Dev"] / decision["Mean"] * 100, np.nan)
    decision["Monitoring Level"] = np.select(
        [decision["CV (%)"] >= 30, decision["CV (%)"] >= 15],
        ["High monitoring", "Moderate monitoring"], default="Regular monitoring"
    )
    decision["Suggested follow-up"] = decision["Monitoring Level"].map({
        "High monitoring": "Validate recent changes with municipal agriculture offices and local market sources.",
        "Moderate monitoring": "Continue monitoring and compare with the next available monthly update.",
        "Regular monitoring": "Maintain routine price monitoring."
    })
    st.dataframe(decision[["Commodity", "Observations", "Mean", "CV (%)", "Monitoring Level", "Suggested follow-up"]].round(2),
                 use_container_width=True)
    st.warning("Monitoring levels are screening indicators based on historical variability, not official price advisories or predictions.")

# Module 6
elif module == "6. Reporting":
    st.header("6. Reporting")
    st.write("Download filtered records and summary tables for documentation and further review.")
    report = get_summary(filtered)
    st.subheader("Commodity Summary Report")
    st.dataframe(report.round(2), use_container_width=True)
    st.download_button("Download commodity summary (CSV)", report.to_csv(index=False).encode("utf-8"),
                       "farmgate_commodity_summary.csv", "text/csv")
    export = filtered[["Commodity", "Geolocation", "Date", "Price"]].copy()
    st.download_button("Download detailed filtered data (CSV)", export.to_csv(index=False).encode("utf-8"),
                       "farmgate_price_records.csv", "text/csv")
    st.caption("Generated from the selected filters and the loaded PSA dataset.")

st.divider()
st.caption("Capstone prototype | Historical analysis and decision support only. Results depend on the available PSA records.")
