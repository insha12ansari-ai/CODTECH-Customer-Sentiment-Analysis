
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Customer feedback dataset
data = {
    "Review": [
        "The product is amazing",
        "I love this service",
        "Very bad experience",
        "The quality is poor",
        "The product is okay",
        "Excellent customer support",
        "Not satisfied with the product",
        "The service is good"
    ]
}

df = pd.DataFrame(data)

# Initialize sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

# Calculate sentiment score
df["Score"] = df["Review"].apply(
    lambda review: analyzer.polarity_scores(review)["compound"]
)

# Classify sentiment
def classify_sentiment(score):
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

df["Sentiment"] = df["Score"].apply(classify_sentiment)

# Display results
print("\nCUSTOMER FEEDBACK SENTIMENT ANALYSIS")
print(df.to_string(index=False))

# Count sentiments
sentiment_count = df["Sentiment"].value_counts()

print("\nSENTIMENT SUMMARY")
print(sentiment_count)

# Save results
df.to_csv("sentiment_results.csv", index=False)

# Create visualization
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Sentiment", hue="Sentiment", legend=False)

plt.title("Customer Feedback Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()

plt.savefig("sentiment_chart.png")
plt.show()

print("\nAnalysis completed successfully!")
print("Results saved successfully!")

