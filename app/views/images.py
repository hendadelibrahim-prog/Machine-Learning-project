import pandas as pd, streamlit as st
from PIL import Image, UnidentifiedImageError
import core

st.page_link("views/home.py", label="Back to Home")
st.title("Fruit image classification")
predict, evaluate = st.tabs(["Predict", "Evaluation"])
with predict:
    names = core.choose("B", core.B_FILES)
    if "K-Means" in names:
        st.info("K-Means has no cluster mapped to Apple, so it can never predict Apple.")
    file = st.file_uploader("One fruit on a plain, light background works best", type=["jpg", "jpeg", "png"])
    if file:
        try:
            img = Image.open(file)
            img.load()
        except (UnidentifiedImageError, OSError):
            st.error("This file is not a readable image. Upload a JPG or PNG.")
            st.stop()
        st.image(img, width=300)
        if st.button("Classify image", type="primary"):
            res = core.predict_image(img, names)
            core.cards({m: (lab, "No probabilities" if p is None else f"Probability {p.max():.1%}") for m, (lab, p) in res.items()}, "B")
            core.agreement([lab for lab, _ in res.values()])
            probs = {m: p for m, (_, p) in res.items() if p is not None}
            if probs:
                st.bar_chart(pd.DataFrame(probs, core.metrics("B")["labels"]), stack=False)
    st.subheader("Performance of the selected models")
    core.show_metrics("B", names)
with evaluate:
    core.dashboard("B", list(core.B_FILES))
    info = core.metrics("B")
    st.subheader("K-Means clusters")
    st.write(f"Silhouette score: {info['silhouette'][0]:.3f} (train), {info['silhouette'][1]:.3f} (test)")
    st.table(pd.DataFrame({"Cluster": list(info["mapping"]), "Label": list(info["mapping"].values())}))
