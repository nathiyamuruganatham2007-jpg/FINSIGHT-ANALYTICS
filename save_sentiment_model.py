
import csv
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Step 1: Load financial news dataset
news = []
sentiments = []

with open("financial_news.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        news.append(row["News"])
        sentiments.append(row["Sentiment"])

print("Dataset loaded successfully!")
print("Total records:", len(news))

# Step 2: Convert news into TF-IDF features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(news)

print("TF-IDF conversion completed!")

# Step 3: Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X, sentiments)

print("Logistic Regression trained successfully!")

# Step 4: Save TF-IDF Vectorizer
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

# Step 5: Save Logistic Regression model
joblib.dump(model, "sentiment_model.pkl")

print("\nModel saved successfully!")
print("Saved: tfidf_vectorizer.pkl")
print("Saved: sentiment_model.pkl")
