import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from flask import Flask, render_template, request, jsonify

nltk.download('stopwords', quiet=True)

app = Flask(__name__)

# Load model and vectorizer
with open('models/sentiment_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    review = data.get('review', '')

    if not review.strip():
        return jsonify({'error': 'Please enter a review'})

    cleaned = preprocess(review)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    probability = model.predict_proba(vectorized)[0]

    label = 'Positive' if prediction == 1 else 'Negative'
    confidence = round(float(max(probability)) * 100, 2)
    emoji = '😊' if label == 'Positive' else '😞'
    color = '#2ecc71' if label == 'Positive' else '#e74c3c'

    return jsonify({
        'label': label,
        'confidence': confidence,
        'emoji': emoji,
        'color': color
    })

if __name__ == '__main__':
    app.run(debug=True)