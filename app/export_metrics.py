"""One-time export of evaluation results and home images. Inference only, nothing is trained."""
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from PIL import Image
from sklearn.metrics import *
from sklearn.model_selection import train_test_split as tts
import core
from core import ROOT, APP
from text_cleaning import clean_text
out = {}

def split(X, y, strat=False):
    a, t, ya, yt = tts(X, y, test_size=.3, random_state=42, stratify=y if strat else None)
    v, te, yv, ye = tts(t, yt, test_size=.5, random_state=42, stratify=yt if strat else None)
    return {"Validation": (v, yv), "Test": (te, ye)}

def save(name):
    plt.tight_layout(); plt.savefig(APP / f"assets/{name}.png", dpi=100); plt.close()

df = pd.read_csv(ROOT / "ML_part1/raw/StudentPerformanceFactors.csv")
rows = {}
for m, f in core.A_FILES.items():
    model, rows[m] = core.load(f"ML_part1/models/{f}.pkl"), {}
    for s, (X, y) in split(df.drop(columns="Exam_Score"), df.Exam_Score).items():
        p = model.predict(X); mse = mean_squared_error(y, p); r2 = r2_score(y, p)
        rows[m][s] = {"MAE": mean_absolute_error(y, p), "MSE": mse, "RMSE": mse ** .5, "R²": r2,
                      "Adjusted R²": 1 - (1 - r2) * (len(y) - 1) / (len(y) - 21)}
out["A"] = {"rows": rows}
plt.figure(figsize=(4, 2.5)); plt.scatter(df.Attendance, df.Exam_Score, s=3, c="#2F6B4F"); plt.ylim(55, 80)
plt.xlabel("Attendance"); plt.ylabel("Exam score"); save("regression")

def classify(y, p, labels):
    P, R, F, _ = precision_recall_fscore_support(y, p, labels=labels, average="macro", zero_division=0)
    return {"Accuracy": accuracy_score(y, p), "Precision (macro)": P, "Recall (macro)": R, "F1 (macro)": F}

def detail(part, m, y, p, labels):
    out[part]["cm"][m] = confusion_matrix(y, p, labels=labels).tolist()
    out[part]["report"][m] = classification_report(y, p, labels=labels, output_dict=True, zero_division=0)

d = np.load(ROOT / "ML_part2/outputs/data.npz")
info = json.loads((ROOT / "ML_part2/outputs/results.json").read_text())["kmeans_extra"]
labels = json.loads((ROOT / "ML_part2/models/img_classes.json").read_text())
out["B"] = {"labels": labels, "rows": {m: {} for m in core.B_FILES}, "cm": {}, "report": {},
            "silhouette": [info["silhouette_train"], info["silhouette_test"]], "mapping": info["mapping"]}
for m, f in core.B_FILES.items():
    model = core.load(f"ML_part2/models/img_{f}.joblib")
    for s, key in [("Validation", "va"), ("Test", "te")]:
        i = d[key]; y = [labels[k] for k in d["y"][i]]
        if m == "K-Means":
            p = [labels[model["mapping"][int(c)]] for c in model["kmeans"].predict(d["Z"][i])]
        else:
            p = [labels[k] for k in model.predict(d["Z"][i])]
        out["B"]["rows"][m][s] = classify(y, p, labels)
    detail("B", m, y, p, labels)
idx = [next(i for i in d["te"] if d["y"][i] == k) for k in range(5)]
strip = np.hstack([d["X_raw"][i].reshape(64, 64, 3) for i in idx])
canvas = Image.new("RGB", (400, 250), "white")
canvas.paste(Image.fromarray((strip * 255).astype("uint8")).resize((400, 80)), (0, 85))
canvas.save(APP / "assets/images.png")

cats = ["business", "entertainment", "politics", "sport", "tech"]
news = [(f.read_text(encoding="utf-8", errors="ignore"), c) for c in cats
        for f in sorted((ROOT / "Ml_part3/bbc_data/bbc" / c).glob("*.txt"))]
X, y = map(pd.Series, zip(*news))
labels = [c.title() for c in cats]
out["C"] = {"labels": labels, "rows": {m: {} for m in core.C_FILES}, "cm": {}, "report": {}}
for m, f in core.C_FILES.items():
    model = core.load(f"Ml_part3/models/text_{f}.joblib")
    for s, (x, t) in split(X, y, True).items():
        t = t.str.title(); p = [v.title() for v in model.predict(x.apply(clean_text))]
        out["C"]["rows"][m][s] = classify(t, p, labels)
    detail("C", m, t, p, labels)
plt.figure(figsize=(4, 2.5)); plt.barh(labels, y.value_counts().sort_index(), color="#2F6B4F")
plt.xlabel("Articles per category"); save("text")
(APP / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
