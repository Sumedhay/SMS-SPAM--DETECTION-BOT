import pandas as pd
import nltk
import re

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download stopwords
nltk.download('stopwords')

# Preprocessing tools
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()


# Text preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [word for word in words if word not in stop_words]

    words = [stemmer.stem(word) for word in words]

    return ' '.join(words)


# Load dataset
data = pd.read_csv("spam.csv", encoding="latin-1")

# Keep required columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Convert labels
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Separate features and labels
X = data['message']
y = data['label']

# Preprocess messages
X = X.apply(preprocess_text)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))


# TF-IDF Vectorization
vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF Training Shape:", X_train_tfidf.shape)
print("TF-IDF Testing Shape:", X_test_tfidf.shape)


# Naive Bayes Classifier
model = MultinomialNB()

model.fit(X_train_tfidf, y_train)

print("Model training completed!")


# Test the model
y_pred = model.predict(X_test_tfidf)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# User SMS prediction
print("\n--- SMS Spam Detection Bot ---")

message = input("Enter your message: ")

message_clean = preprocess_text(message)

message_tfidf = vectorizer.transform([message_clean])

prediction = model.predict(message_tfidf)

if prediction[0] == 1:
    print("Prediction: SPAM")
else:
    print("Prediction: HAM")