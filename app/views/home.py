import streamlit as st
from core import APP

st.title("Machine Learning Prediction System")
st.write("Predict exam scores, recognise fruit and sort news articles, then compare how each trained model performs.")
items = [("regression", "Student exam score", "Estimate a score from study habits and background."),
         ("images", "Fruit images", "Classify apple, cucumber, orange, raspberry or blackberry."),
         ("text", "News text", "Sort an article into one of five news categories.")]
for col, (page, title, text) in zip(st.columns(3), items):
    with col.container(border=True):
        st.image(str(APP / f"assets/{page}.png"))
        st.subheader(title)
        st.write(text)
        if st.button("Explore", key=page, type="primary", width="stretch"):
            st.switch_page(f"views/{page}.py")
