
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Page Configuration
st.set_page_config(
    page_title="Customer Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #243b64;
}
</style>
""", unsafe_allow_html=True)

# Title
st.title("📊 Customer Feedback Sentiment Analysis")
st.markdown("### Understand Customer Opinions Using NLP")
st.write("Analyze customer reviews and identify their sentiments.")

# Load dataset
df = pd.read_csv("sentiment_results.csv")

# Sidebar
st.sidebar.title("Dashboard Menu")

search = st.sidebar.text_input("Search Customer Review")

sentiment_filter = st.sidebar.multiselect(
    "Filter Sentiment",
    options=["Positive", "Negative", "Neutral"],
    default=["Positive", "Negative", "Neutral"]
)

# Metrics
positive = (df["Sentiment"] == "Positive").sum()
negative = (df["Sentiment"] == "Negative").sum()
neutral = (df["Sentiment"] == "Neutral").sum()

st.subheader("📈 Sentiment Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Reviews", len(df))
col2.metric("😊 Positive", positive)
col3.metric("😞 Negative", negative)
col4.metric("😐 Neutral", neutral)

st.divider()

# Charts
left, right = st.columns(2)

with left:
    st.subheader("Sentiment Distribution")

    counts = df["Sentiment"].value_counts()

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Customer Sentiment")
    st.pyplot(fig)

with right:
    st.subheader("Sentiment Comparison")

    fig, ax = plt.subplots(figsize=(6, 4))

    counts.plot(kind="bar", ax=ax)

    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Reviews")
    ax.set_title("Review Count")

    st.pyplot(fig)

st.divider()

# Customer Reviews
st.subheader("📝 Customer Feedback Details")

filtered_df = df[
    df["Sentiment"].isin(sentiment_filter)
]

if search:
    filtered_df = filtered_df[
        filtered_df["Review"].str.contains(
            search, case=False, na=False
        )
    ]

st.dataframe(filtered_df, use_container_width=True)

# Download results
csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Analysis Report",
    data=csv,
    file_name="customer_sentiment_report.csv",
    mime="text/csv"
)

st.success("Customer Sentiment Analysis Completed!")
