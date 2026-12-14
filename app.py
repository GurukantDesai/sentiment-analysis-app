import streamlit as st
import joblib

# Page configuration
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="💬",
    layout="centered"
)

# Load trained models
@st.cache_resource
def load_models():
    model_bow = joblib.load("models/model_bow.pkl")
    bow_vectorizer = joblib.load("models/bow_vectorizer.pkl")

    model_tfidf = joblib.load("models/model_tfidf.pkl")
    tfidf_vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

    encoder = joblib.load("models/label_encoder.pkl")

    return (
        model_bow,
        bow_vectorizer,
        model_tfidf,
        tfidf_vectorizer,
        encoder
    )

model_bow, bow_vectorizer, model_tfidf, tfidf_vectorizer, encoder = load_models()

# UI
st.title("💬 Sentiment Analysis")
st.write("Analyze the sentiment of any text using Machine Learning.")

st.divider()

# Model selection
model_choice = st.selectbox(
    "Select Model",
    ["Bag of Words (88%)", "TF-IDF (85%)"]
)

# User input
user_text = st.text_area(
    "Enter your text or review:",
    placeholder="Example: This product is amazing! I really love it.",
    height=150
)

# Prediction
if st.button("Analyze Sentiment", type="primary"):

    if user_text.strip() == "":
        st.warning("Please enter some text first.")

    else:
        if model_choice == "Bag of Words (88%)":
            vectorizer = bow_vectorizer
            model = model_bow
        else:
            vectorizer = tfidf_vectorizer
            model = model_tfidf

        # Convert text into numerical features
        transformed_text = vectorizer.transform([user_text])

        # Predict sentiment
        prediction = model.predict(transformed_text)

        # Convert encoded label back to original sentiment
        sentiment = encoder.inverse_transform(prediction)[0]

        st.divider()
        st.subheader("Prediction Result")

        st.success(f"Predicted Sentiment: {sentiment}")
