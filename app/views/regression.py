import pandas as pd, streamlit as st
import core

st.page_link("views/home.py", label="Back to Home")
st.title("Student exam score")
predict, evaluate = st.tabs(["Predict", "Evaluation"])
with predict:
    names = core.choose("A", core.A_FILES)
    num, cats = core.schema()
    manual, upload = st.tabs(["One student", "CSV file"])
    with manual, st.form("student"):
        limits = {"Hours_Studied": (0, 80, 20), "Attendance": (0, 100, 80), "Sleep_Hours": (0, 24, 7),
                  "Previous_Scores": (0, 100, 75), "Tutoring_Sessions": (0, 20, 1), "Physical_Activity": (0, 20, 3)}
        cols, row = st.columns(3), {}
        for i, c in enumerate(num + list(cats)):
            box = cols[i % 3]
            row[c] = box.number_input(c.replace("_", " "), *limits[c]) if c in num else box.selectbox(c.replace("_", " "), cats[c])
        if st.form_submit_button("Predict", type="primary"):
            preds = {m: p[0] for m, p in core.predict_scores(pd.DataFrame([row]), names).items()}
            core.cards({m: (f"{v:.2f}", "Predicted Exam_Score") for m, v in preds.items()}, "A")
            if len(preds) > 1:
                gap = max(preds.values()) - min(preds.values())
                (st.success if gap < 1 else st.warning)(f"The predictions differ by {gap:.2f} points ({'close' if gap < 1 else 'disagreement'}; under 1 point counts as close).")
    with upload:
        file = st.file_uploader("CSV with one student per row", type="csv")
        if file:
            try:
                df = pd.read_csv(file)
                X, errors, ignored = core.validate_csv(df)
            except (ValueError, UnicodeDecodeError) as e:
                X, errors, ignored = None, [f"Could not read the CSV: {e}"], []
            if ignored:
                st.info("Ignored extra columns: " + ", ".join(ignored))
            for e in errors:
                st.error(e)
            if X is not None:
                if X.isna().any().any():
                    st.info("Blank values are filled by the saved training imputers.")
                out = df.copy()
                for m, p in core.predict_scores(X, names).items():
                    out[f"Predicted_Exam_Score ({m})"] = p.round(2)
                st.dataframe(out)
                st.download_button("Download results", out.to_csv(index=False), "predictions.csv", "text/csv")
    st.subheader("Performance of the selected models")
    core.show_metrics("A", names)
with evaluate:
    core.dashboard("A", list(core.A_FILES))
    st.caption("Adjusted R² is derived from R², the split size and 20 encoded features.")
