import json, sys
from pathlib import Path
import joblib, nltk, numpy as np, pandas as pd, streamlit as st
from PIL import Image, ImageOps

APP = Path(__file__).resolve().parent
ROOT = APP.parent
nltk.data.path.insert(0, str(APP / "nltk_data"))  # bundled stopwords, works offline
sys.path[:0] = [str(ROOT / "ML_part2/part_b_images"), str(ROOT / "Ml_part3/gui")]

A_FILES = {"Linear Regression": "linear_regression_pipeline", "KNN": "knn_pipeline"}
B_FILES = {"Logistic Regression": "logreg", "KNN": "knn", "Voting (LR+KNN)": "voting", "K-Means": "kmeans"}
C_FILES = {"Logistic Regression": "logreg", "Linear SVM": "svm"}


@st.cache_resource
def load(rel):
    return joblib.load(ROOT / rel)


def metrics(part):
    return json.loads((APP / "metrics.json").read_text())[part]


def best_model(part):
    split, key, low = {"A": ("Validation", "RMSE", True), "B": ("Validation", "Accuracy", False),
                       "C": ("Validation", "F1 (macro)", False)}[part]
    rows = metrics(part)["rows"]
    pick = (min if low else max)(rows, key=lambda m: rows[m][split][key])
    tied = [m for m in rows if rows[m][split][key] == rows[pick][split][key]]
    return pick, tied, f"{split} {key}"


def choose(part, names):
    mode = st.radio("Models", ["Run all models", "Select one model"], horizontal=True, key=f"mode{part}")
    return list(names) if mode == "Run all models" else [st.selectbox("Model", names, key=f"one{part}")]


def table(part, names, split):
    rows = metrics(part)["rows"]
    df = pd.DataFrame({m: rows[m][split] for m in names}).T
    best = best_model(part)[1]
    st.dataframe(df.style.format("{:.4f}").apply(
        lambda r: ["background-color:#CFE5D8" if r.name in best else ""] * len(r), axis=1))
    return df


def show_metrics(part, names):
    pick, tied, rule = best_model(part)
    who = " and ".join(tied)
    st.caption(f"Highlighted: best by {rule} ({who}{', tied' if len(tied) > 1 else ''}). Saved results, not computed from your input.")
    for split in ("Validation", "Test"):
        st.markdown(f"**{split} set**")
        table(part, names, split)


def dashboard(part, names):
    data = metrics(part)
    show_metrics(part, names)
    split = st.radio("Chart split", ["Validation", "Test"], horizontal=True, key=f"split{part}")
    df = pd.DataFrame({m: data["rows"][m][split] for m in names}).T
    for col, key in zip(st.columns(len(df.columns)), df.columns):
        col.caption(key)
        col.bar_chart(df[key], color="#2F6B4F")
    if "cm" not in data:
        return
    st.subheader("Test set detail")
    for tab, m in zip(st.tabs(names), names):
        with tab:
            lab = data["labels"]
            st.caption("Confusion matrix: rows are true classes, columns are predictions.")
            st.dataframe(pd.DataFrame(data["cm"][m], lab, lab).style.background_gradient(cmap="Greens"))
            rep = pd.DataFrame(data["report"][m]).T.loc[lab]
            st.dataframe(rep.style.format("{:.3f}", subset=["precision", "recall", "f1-score"]).format("{:.0f}", subset=["support"]))
            st.bar_chart(rep[["precision", "recall", "f1-score"]], stack=False)


def agreement(preds):
    if len(preds) > 1:
        if len(set(preds)) == 1:
            st.success("All selected models agree.")
        else:
            st.warning("The models disagree.")


def cards(results, part):
    best = best_model(part)[1]
    for col, (m, (value, note)) in zip(st.columns(len(results)), results.items()):
        with col.container(border=True):
            st.metric(m + (" ★" if m in best else ""), value)
            st.caption(note)


def schema():
    pre = load("ML_part1/models/preprocessor.pkl")
    num, cats = [], {}
    for name, pipe, cols in pre.transformers_:
        if name == "num":
            num = list(cols)
        elif name != "remainder":
            cats.update({c: list(v) for c, v in zip(cols, pipe.named_steps["encoder"].categories_)})
    return num, cats


def validate_csv(df):
    """Returns (clean features or None, errors, ignored columns). Blanks stay NaN for the saved imputers."""
    df = df.rename(columns=lambda c: str(c).strip())
    num, cats = schema()
    need = num + list(cats)
    ignored = [c for c in df.columns if c not in need]
    missing = [c for c in need if c not in df.columns]
    if missing or df.empty:
        return None, [f"Missing required columns: {', '.join(missing)}" if missing else "The file has no rows."], ignored
    X, errors = pd.DataFrame(index=df.index), []
    for c in num:
        X[c] = pd.to_numeric(df[c], errors="coerce")
        bad = df[c].notna() & X[c].isna()
        if bad.any():
            errors.append(f"{c}: non-numeric values such as {df[c][bad].iloc[0]!r}")
    for c, allowed in cats.items():
        X[c] = pd.Series([v.strip() if isinstance(v, str) else v for v in df[c]], df.index, dtype=object)
        bad = X[c].notna() & ~X[c].isin(allowed)
        if bad.any():
            errors.append(f"{c}: unknown value {X[c][bad].iloc[0]!r} (allowed: {', '.join(allowed)})")
    return (None if errors else X), errors, ignored


def predict_scores(X, names):
    return {m: load(f"ML_part1/models/{A_FILES[m]}.pkl").predict(X) for m in names}


def predict_image(img, names):
    import features as F
    img = ImageOps.exif_transpose(img).convert("RGBA")
    img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")
    m = "ML_part2/models/img_"
    x = F.extract_features(F.load_and_resize(img))[None]
    z = load(m + "pca.joblib").transform(load(m + "scaler.joblib").transform(x))
    labels, out = metrics("B")["labels"], {}
    for name in names:
        model = load(f"{m}{B_FILES[name]}.joblib")
        if name == "K-Means":
            out[name] = (labels[model["mapping"][int(model["kmeans"].predict(z)[0])]], None)
        else:
            p = model.predict_proba(z)[0]
            out[name] = (labels[int(p.argmax())], p)
    return out


def predict_text(text, names):
    from text_cleaning import clean_text
    cleaned, out = clean_text(text), {}
    for name in names:
        model = load(f"Ml_part3/models/text_{C_FILES[name]}.joblib")
        if not cleaned or model.named_steps["vectorizer"].transform([cleaned]).nnz == 0:
            out[name] = ("No known words", None)
            continue
        conf = model.predict_proba([cleaned])[0].max() if name == "Logistic Regression" else None
        out[name] = (str(model.predict([cleaned])[0]).title(), conf)
    return out
