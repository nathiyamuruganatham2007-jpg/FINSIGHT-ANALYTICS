
import csv

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Step 1: Load the dataset
news = []
sentiments = []

with open("financial_news.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        news.append(row["News"])
        sentiments.append(row["Sentiment"])

print("Financial news dataset loaded successfully!")

# Step 2: Convert news into TF-IDF features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(news)

print("TF-IDF conversion completed!")

# Step 3: Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X, sentiments)

print("Logistic Regression model trained successfully!")

# Step 4: Predict new financial news
print("\n===== FINANCIAL NEWS SENTIMENT PREDICTION =====")

while True:

    headline = input("\nEnter a financial news headline (or type exit): ")

    if headline.lower() == "exit":
        print("Prediction program closed.")
        break

    # Convert new headline into TF-IDF features
    headline_vector = vectorizer.transform([headline])

    # Predict sentiment
    prediction = model.predict(headline_vector)

    print("Predicted Sentiment:", prediction[0])
