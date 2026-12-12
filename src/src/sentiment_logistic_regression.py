
import csv

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load dataset
news = []
sentiments = []

with open("financial_news.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        news.append(row["News"])
        sentiments.append(row["Sentiment"])

print("Total News Records:", len(news))

# Step 2: Convert text into TF-IDF features
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(news)
y = sentiments

print("TF-IDF conversion completed!")

# Step 3: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])

# Step 4: Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Step 5: Train model
model.fit(X_train, y_train)

print("\nLogistic Regression model trained successfully!")

# Step 6: Make predictions
y_pred = model.predict(X_test)

# Step 7: Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nSentiment Analysis Completed!")
