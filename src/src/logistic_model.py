
import csv
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Read the financial news dataset
news = []
sentiments = []

with open("data/financial_news.csv", "r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    print("CSV HEADERS:", reader.fieldnames)

    for row in reader:
        news.append(clean_text(row["News"]))
        sentiments.append(row["Sentiment"])


# Check sentiment distribution
print("\nSentiment Distribution:")

for sentiment in set(sentiments):
    print(sentiment, ":", sentiments.count(sentiment))

print("\nTotal News Records:", len(news))



# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    news,
    sentiments,
    test_size=0.5,
    random_state=42,
    stratify=sentiments

)


# Convert text into TF-IDF numerical values
vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# Create Logistic Regression model
model = LogisticRegression(max_iter=1000)


# Train the model
model.fit(X_train_tfidf, y_train)

print("Logistic Regression model trained successfully!")


# Test model performance
predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))


# Test with new financial news
new_news = [
    "Company profits increased this year",
    "The company reported a major loss"
]

cleaned_news = [clean_text(text) for text in new_news]

new_X = vectorizer.transform(cleaned_news)

new_predictions = model.predict(new_X)


# Display predictions
print("\nNews Predictions:")

for headline, prediction in zip(new_news, new_predictions):
    print("News:", headline)
    print("Predicted Sentiment:", prediction)
    print("-------------------------")
