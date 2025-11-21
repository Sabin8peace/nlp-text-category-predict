import pandas as pd
import re
import nltk
import joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Ensure necessary resources are downloaded
nltk.download('punkt')          # for tokenization
nltk.download('stopwords')      # for stop words
nltk.download('wordnet')        # for lemmatization
nltk.download('omw-1.4')        # WordNet lemmatizer data
nltk.download('punkt_tab')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
df = pd.read_csv('bbc_data.csv')


def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    cleaned = [lemmatizer.lemmatize(word)
               for word in tokens if word not in stop_words]
    return ' '.join(cleaned)


df['clean_text'] = df['data'].apply(preprocess)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])
y = df['labels']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
clf = MultinomialNB()
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)


def predict_text(input_data):
    sample_text_cleaned = preprocess(input_data)
    sample_vector = vectorizer.transform([sample_text_cleaned])
    predicted_category = clf.predict(sample_vector)
    return predicted_category[0]

    # print("Predicted Category:", predicted_category[0])
