import re
import nltk
import joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download NLTK resources (fast if already present)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Load saved model & vectorizer
clf = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    cleaned = [lemmatizer.lemmatize(word)
               for word in tokens if word not in stop_words]
    return " ".join(cleaned)


def predict_text(input_text):
    cleaned = preprocess(input_text)
    vector = vectorizer.transform([cleaned])
    return clf.predict(vector)[0]
