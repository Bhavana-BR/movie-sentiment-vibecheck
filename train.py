import numpy as np
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import os

# Download NLTK data
nltk.download('stopwords')
nltk.download('punkt')

# ─── LOAD IMDB DATASET ────────────────────────────────────
print("Loading IMDB dataset...")
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load raw IMDB data
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=10000)

# Get word index
word_index = imdb.get_word_index()
reverse_word_index = {v: k for k, v in word_index.items()}

def decode_review(encoded):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded])

print("Decoding reviews...")
x_train_text = [decode_review(x) for x in x_train]
x_test_text = [decode_review(x) for x in x_test]

# ─── TEXT PREPROCESSING ───
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

print("Preprocessing text... (this may take a few minutes)")
x_train_clean = [preprocess(r) for r in x_train_text]
x_test_clean = [preprocess(r) for r in x_test_text]

# ─── TF-IDF VECTORIZATION ─────────────────────────────────
print("Vectorizing...")
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(x_train_clean)
X_test = vectorizer.transform(x_test_clean)

# ─── TRAIN MODEL ──────────────────────────────────────────
print("Training Logistic Regression model...")
model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train, y_train)

# ─── EVALUATE ─────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

# ─── SAVE MODEL & VECTORIZER ──────────────────────────────
os.makedirs('models', exist_ok=True)
with open('models/sentiment_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('models/vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("\n✅ Model and vectorizer saved to models/")
print("Training complete!")