# 🍿 VibeCheck — Movie Review Sentiment Analyser

A fun and interactive web app that analyses movie reviews and tells you if the vibe is positive or negative using Natural Language Processing and Machine Learning.

## 📌 Overview

Trained on 50,000 IMDB movie reviews, VibeCheck uses TF-IDF vectorization and Logistic Regression to classify the sentiment of any movie review with 88.5% accuracy.

## 🎯 Features

- Real-time sentiment classification (Positive / Negative)
- 88.5% test accuracy on IMDB dataset
- Text preprocessing with stopword removal and stemming
- Confidence score with visual meter
- Interactive Flask web interface
- Example reviews to try instantly

## 🛠️ Tech Stack

- **Language:** Python 3.11
- **ML:** Scikit-learn, Logistic Regression, TF-IDF
- **NLP:** NLTK, PorterStemmer, Stopword Removal
- **Web Framework:** Flask
- **Dataset:** IMDB Movie Reviews (50,000 reviews)

## 📁 Project Structure

```
movie-sentiment-vibecheck/
├── app.py               # Flask web application
├── train.py             # Model training script
├── templates/
│   └── index.html       # VibeCheck web interface
├── models/
│   ├── sentiment_model.pkl   # Trained model
│   └── vectorizer.pkl        # TF-IDF vectorizer
└── README.md
```

## 🚀 How to Run

**1. Clone the repository:**
```bash
git clone https://github.com/Bhavana-BR/movie-sentiment-vibecheck.git
cd movie-sentiment-vibecheck
```

**2. Install dependencies:**
```bash
pip install flask scikit-learn nltk numpy
```

**3. Run the app:**
```bash
python app.py
```

**4. Open browser:**
```
http://127.0.0.1:5000
```

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | **88.54%** |
| Positive Precision | 88% |
| Negative Precision | 89% |
| Training Data | 25,000 reviews |
| Test Data | 25,000 reviews |

## 🧠 How It Works

1. User enters a movie review
2. Text is cleaned — lowercased, punctuation removed
3. Stopwords removed and words stemmed using NLTK
4. TF-IDF converts text to numerical features
5. Logistic Regression predicts Positive or Negative
6. Result shown with confidence score

## 👩‍💻 Author

**Bhavana B R**