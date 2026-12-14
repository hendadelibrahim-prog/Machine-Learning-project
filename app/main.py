import streamlit as st
st.set_page_config(page_title="Machine Learning Prediction System", layout="wide")
st.navigation([st.Page("views/home.py", title="Home", default=True),
               st.Page("views/regression.py", title="Exam score"),
               st.Page("views/images.py", title="Fruit images"),
               st.Page("views/text.py", title="News text")], position="top").run()
