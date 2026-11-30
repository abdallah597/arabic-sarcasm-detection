"""Arabic Sarcasm Detector (Streamlit).

Uses the TF-IDF (1-2 grams, 10,000 features) + Logistic Regression model from the
notebook. On first run the app trains this model on the ArSarcasm-v2 training set
(downloaded from the dataset's public repo if data/training_data.csv is missing).
"""
import os
import re
import urllib.request

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

DATA_DIR = "data"
TRAIN_PATH = os.path.join(DATA_DIR, "training_data.csv")
TRAIN_URL = (
    "https://raw.githubusercontent.com/iabufarha/ArSarcasm-v2/main/"
    "ArSarcasm-v2/training_data.csv"
)

st.set_page_config(
    page_title="Arabic Sarcasm Detector | كاشف السخرية العربي",
    page_icon="😏",
    layout="centered",
)


def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+|#", "", text)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = text.replace("ـ", "")
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ى", "ي", text)
    text = re.sub("ؤ", "و", text)
    text = re.sub("ئ", "ي", text)
    text = re.sub(r"[^\u0621-\u064A\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource(show_spinner="Training the model on ArSarcasm-v2 (first run only)...")
def load_models():
    if not os.path.exists(TRAIN_PATH):
        os.makedirs(DATA_DIR, exist_ok=True)
        urllib.request.urlretrieve(TRAIN_URL, TRAIN_PATH)
    df = pd.read_csv(TRAIN_PATH).drop_duplicates()
    X = df["tweet"].apply(clean_text)
    y = df["sarcasm"].astype(bool)
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    features = vectorizer.fit_transform(X)
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(features, y)
    return vectorizer, model


tfidf, lr_model = load_models()

st.title("😏 Arabic Sarcasm Detector")
st.subheader("كاشف السخرية في النصوص العربية")
st.write("Enter an Arabic tweet or sentence below to check if it contains sarcasm.")
st.write("اكتب تغريدة أو جملة عربية بالأسفل لتتحقق مما إذا كانت تحتوي على سخرية أم لا.")

user_input = st.text_area("Your Tweet / التغريدة", height=100, placeholder="اكتب هنا...")

if st.button("Analyze / تحليل"):
    if user_input.strip() == "":
        st.warning("Please enter some text first! / من فضلك اكتب نصاً أولاً!")
    else:
        features = tfidf.transform([clean_text(user_input)])
        prediction = bool(lr_model.predict(features)[0])
        probabilities = lr_model.predict_proba(features)[0]
        st.markdown("---")
        if prediction:
            st.error("### 😏 Result: Sarcastic (ساخر)")
            st.progress(float(probabilities[1]))
            st.write(f"Confidence: {probabilities[1]:.2%}")
        else:
            st.success("### 📝 Result: Not Sarcastic (غير ساخر)")
            st.progress(float(probabilities[0]))
            st.write(f"Confidence: {probabilities[0]:.2%}")
        st.caption(
            "Baseline TF-IDF + Logistic Regression model. On the ArSarcasm-v2 test set "
            "its sarcasm-class F1 is 0.49; the notebook's best model (MARBERT) reaches 0.61."
        )
