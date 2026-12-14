from pathlib import Path

import joblib
import streamlit as st

from text_cleaning import clean_text

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@st.cache_resource
def load_model(file_name):
    return joblib.load(MODELS_DIR / file_name)


def text_tab():
    st.header("News Text Classification")

    choice = st.selectbox("Model", ["Linear SVM", "Logistic Regression"])
    text = st.text_area("Paste a news article", height=250)

    if st.button("Predict", key="text_predict"):
        cleaned = clean_text(text)
        if not cleaned:
            st.warning("Please enter some English text.")
            return

        file_name = "text_svm.joblib" if choice == "Linear SVM" else "text_logreg.joblib"
        prediction = load_model(file_name).predict([cleaned])[0]
        st.success(f"Category: {prediction}")


if __name__ == "__main__":
    text_tab()