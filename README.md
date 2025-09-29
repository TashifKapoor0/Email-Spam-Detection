1. 📧 Spam Email Detection Chatbot

This project is a **Streamlit-based chatbot** that detects whether an email message is **Spam or Ham (Not Spam)** using **Natural Language Processing (NLP)** and **Machine Learning**.

2. ✨ Features

- 📝 **Preprocessing**: Lowercasing, punctuation removal, tokenization, stopword removal, stemming.  
- 📊 **TF-IDF Vectorization** for feature extraction.  
- 🧠 **Logistic Regression Classifier** trained on spam dataset.  
- 💾 Automatic saving/loading of trained model (`spam_classifier.pkl`) and vectorizer (`tfidf_vectorizer.pkl`).  
- 🎨 Modern UI with styled input boxes and prediction results.  
- ⚡ Instant spam/ham prediction for user-provided messages.  

3. 🛠️ Tech Stack

- **Python 3.8+**
- **NLTK** – Text preprocessing (tokenization, stopwords, stemming)  
- **Scikit-learn** – TF-IDF vectorization & Logistic Regression  
- **Joblib** – Model persistence  
- **Streamlit** – Interactive web app  

4. 📂 Project Structure

spam-email-detection/
│── app.py # Main Streamlit app
│── spam mail.csv # Dataset (messages + labels)
│── spam_classifier.pkl # Trained ML model (auto-generated)
│── tfidf_vectorizer.pkl # Trained vectorizer (auto-generated)
│── requirements.txt # Dependencies
│── README.md # Documentation
│── .gitignore # Ignore unnecessary files

5. 🚀 Getting Started

1. Clone the repository:

git clone https://github.com/<your-username>/spam-email-detection.git
cd spam-email-detection

2. Install dependencies:

pip install -r requirements.txt

3. Download NLTK resources (first run only):

import nltk
nltk.download('punkt')
nltk.download('stopwords')

4. Run the app:

streamlit run app.py
App will open in your browser at http://localhost:8501.

6. 📊 Dataset:

File: spam mail.csv

Columns:
Category → ham / spam
Masseges → email subject or message