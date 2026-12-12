
import csv
import re
from sklearn.feature_extraction.text import TfidfVectorizer

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Read financial news dataset
news = []
sentiments = []

with open("data/financial_news.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        news.append(clean_text(row["News"]))
        sentiments.append(row["Sentiment"])


# Convert news text into numerical values
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(news)

# Display results
print("Original News Count:", len(news))
print("TF-IDF Matrix Shape:", X.shape)

print("\nWords identified by TF-IDF:")
print(vectorizer.get_feature_names_out())

print("\nTF-IDF Numerical Matrix:")
print(X.toarray())
