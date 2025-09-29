import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import streamlit as st
import os

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

# Function to preprocess text
def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Tokenize
    tokens = word_tokenize(text)
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    # Stemming
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(word) for word in tokens]
    return ' '.join(tokens)

# Load and preprocess dataset
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('spam mail.csv')
    except FileNotFoundError:
        st.error("Error: 'spam mail.csv' not found. Please ensure the file is in the same directory as this script.")
        return None
    df['Masseges'] = df['Masseges'].astype(str).apply(preprocess_text)
    df['Category'] = df['Category'].map({'ham': 0, 'spam': 1})
    return df

# Train model and save it
def train_model(df):
    model_file = 'spam_classifier.pkl'
    vectorizer_file = 'tfidf_vectorizer.pkl'
    
    if os.path.exists(model_file) and os.path.exists(vectorizer_file):
        model = joblib.load(model_file)
        vectorizer = joblib.load(vectorizer_file)
    else:
        X = df['Masseges']
        y = df['Category']
        vectorizer = TfidfVectorizer(max_features=3000)
        X_tfidf = vectorizer.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)
        model = LogisticRegression()
        model.fit(X_train, y_train)
        # Save model and vectorizer
        joblib.dump(model, model_file)
        joblib.dump(vectorizer, vectorizer_file)
        # Display accuracy
        y_pred = model.predict(X_test)
        st.write(f"Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    
    return model, vectorizer

# Streamlit UI
def main():
    st.set_page_config(page_title="Spam Email Detection Chatbot", layout="centered")
    
    # Custom CSS for styling
    st.markdown("""
        <style>
        .main {background-color: #f0f2f6;}
        .stTextInput > div > div > input {border: 2px solid #4CAF50; border-radius: 5px; padding: 10px;}
        .prediction-box {background-color: #e8f5e9; border: 2px solid #4CAF50; border-radius: 10px; padding: 15px; margin-top: 20px; text-align: center;}
        .spam {background-color: #ffebee; border: 2px solid #ef5350;}
        h1 {color: #2e7d32;}
        </style>
    """, unsafe_allow_html=True)
    
    st.title("📧 Spam Email Detection Chatbot")
    st.write("Enter an email subject or message to check if it's spam or ham.")
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Train model
    model, vectorizer = train_model(df)
    
    # User input
    user_input = st.text_input("Enter email subject/message:", placeholder="Type here...")
    
    if user_input:
        # Preprocess and predict
        processed_input = preprocess_text(user_input)
        input_tfidf = vectorizer.transform([processed_input])
        prediction = model.predict(input_tfidf)[0]
        prediction_label = "Ham (Not Spam)" if prediction == 0 else "Spam"
        prediction_class = "prediction-box" if prediction == 0 else "prediction-box spam"
        
        # Display result
        st.markdown(f"<div class='{prediction_class}'><h3>Prediction: {prediction_label}</h3></div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()