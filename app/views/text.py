import pandas as pd, streamlit as st
import core

st.page_link("views/home.py", label="Back to Home")
st.title("News text classification")
predict, evaluate = st.tabs(["Predict", "Evaluation"])
with predict:
    names = core.choose("C", core.C_FILES)
    typed, upload = st.tabs(["Type or paste", "TXT files"])
    with typed:
        st.text_area("News article (English)", height=250, key="article")
        a, b = st.columns(2)
        go = a.button("Classify news", type="primary")
        b.button("Clear text", on_click=lambda: st.session_state.update(article=""))
        if go:
            res = core.predict_text(st.session_state.article, names)
            if all(v == "No known words" for v, _ in res.values()):
                st.warning("Enter an English news article. None of this text is in the model vocabulary.")
            else:
                core.cards({m: (v, "No probability" if p is None else f"Probability {p:.1%}") for m, (v, p) in res.items()}, "C")
                core.agreement([v for v, _ in res.values()])
    with upload:
        files = st.file_uploader("One article per file; add several for a batch", type="txt", accept_multiple_files=True)
        if files:
            rows = []
            for f in files:
                res = core.predict_text(f.getvalue().decode("utf-8", errors="ignore"), names)
                row = {"File": f.name, **{m: v for m, (v, _) in res.items()}}
                if len(names) > 1:
                    row["Agree"] = len({v for v, _ in res.values()}) == 1
                rows.append(row)
            out = pd.DataFrame(rows)
            st.dataframe(out, hide_index=True)
            st.download_button("Download results", out.to_csv(index=False), "news_predictions.csv", "text/csv")
    st.subheader("Performance of the selected models")
    core.show_metrics("C", names)
with evaluate:
    core.dashboard("C", list(core.C_FILES))
