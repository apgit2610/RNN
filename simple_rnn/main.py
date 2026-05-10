# Step 1: Import Libraries and Load the Model
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import streamlit as st

# Page config
st.set_page_config(
    page_title="IMDB Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# Load dataset + model
@st.cache_resource
def load_resources():
    word_index = imdb.get_word_index()
    reverse_word_index = {value: key for key, value in word_index.items()}
    model = load_model('simple_rnn_imdb.h5')
    return word_index, reverse_word_index, model

word_index, reverse_word_index, model = load_resources()

# Helper functions
def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

# Sidebar
st.sidebar.title("Set Threshold")
threshold = st.sidebar.slider("Sentiment Threshold", 0.0, 1.0, 0.5)

st.sidebar.markdown("### ℹ️ About")
st.sidebar.write(
    "This app uses a Simple RNN model trained on the IMDB dataset "
    "to classify movie reviews as Positive or Negative."
)

# Main UI
st.markdown("<h1 style='text-align: center;'>🎬 IMDB Sentiment Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Analyze movie reviews using Deep Learning</p>", unsafe_allow_html=True)

# Example button
if st.button("Try Example Review"):
    example = "This movie was absolutely fantastic with brilliant acting and storyline!"
    st.session_state.review = example

# Text input
user_input = st.text_area(
    "✍️ Enter your movie review:",
    value=st.session_state.get("review", ""),
    height=150
)

# Prediction
if st.button("🔍 Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a review first.")
    else:
        with st.spinner("Analyzing..."):
            processed = preprocess_text(user_input)
            prediction = model.predict(processed)[0][0]

        sentiment = "Positive 😊" if prediction > threshold else "Negative 😞"

        # Result card
        st.markdown("---")
        st.subheader("Result")

        col1, col2 = st.columns(2)

        with col1:
            if prediction > threshold:
                st.success(f"Sentiment: {sentiment}")
            else:
                st.error(f"Sentiment: {sentiment}")

        with col2:
            st.metric("Confidence Score", f"{prediction:.4f}")

        # Progress bar
        st.progress(float(prediction))

        # Interpretation
        st.markdown("### Interpretation")
        if prediction > 0.75:
            st.write("Strongly Positive Review 😁")
        elif prediction > threshold:
            st.write("Slightly Positive Review 🙂")
        elif prediction > 0.25:
            st.write("Slightly Negative Review 😐")
        else:
            st.write("Strongly Negative Review ☹️")

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center;'>Built using Streamlit & TensorFlow</p>",
    unsafe_allow_html=True
)