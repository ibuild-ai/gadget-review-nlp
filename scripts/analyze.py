"""Gadget Review Intelligence: sentiment model + complaint-driver analysis.

Data: Amazon Reviews (multilingual corpus, English subset), SetFit/amazon_reviews_multi_en
on Hugging Face. Reviews are filtered to electronics and gadgets with a keyword rule.

Usage: python scripts/analyze.py   (expects data/train.parquet and data/test.parquet)
Writes: results/metrics.json, results/aspects.csv, results/top_terms.csv, images/*.png
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
RES, IMG = ROOT / "results", ROOT / "images"

GADGET = re.compile(
    r"\b(phone|iphone|android|samsung|charger|charging|charge[sd]?|cable|usb|battery|batteries|headphones?|earbuds?|"
    r"earphones?|headset|speaker|bluetooth|laptop|tablet|ipad|kindle|screen protector|keyboard|mouse|monitor|"
    r"power bank|adapter|smart ?watch|camera|tripod|router|wifi|hdmi|remote|microphone|mic|airpods|stylus)\b",
    re.I,
)

ASPECTS = {
    "Battery life": r"\bbattery|batteries|hold (a )?charge|dies? (fast|quickly)|drain",
    "Charging & cables": r"\bcharg(e|er|ing)\b|\bcable|\bcord\b|\busb\b|\bport\b|plug",
    "Sound quality": r"\bsound|audio|volume|bass|noise|hear\b|speaker quality",
    "Connectivity": r"bluetooth|pair(ing|ed)?\b|connect(ion|ivity|ed|s)?\b|disconnect|wifi|signal",
    "Durability & build": r"\bbr(oke|oken|eak|eaks)\b|stopped working|cheap(ly)? made|flimsy|crack(ed)?|fell apart|quality",
    "Fit & comfort": r"\bfit(s)?\b|comfort|size|too (big|small|tight|loose)",
    "Screen & display": r"\bscreen|display|touch|glass|bubble",
    "Price & value": r"\bprice|value|worth|money|cheap\b|expensive|refund",
    "Delivery & packaging": r"\bshipp|deliver|arriv|package|packaging|box\b",
    "Seller & support": r"customer service|seller|return(ed|ing)?\b|warranty|replacement|contact(ed)?",
}


def load() -> pd.DataFrame:
    parts = []
    for split in ("train", "test"):
        d = pd.read_parquet(ROOT / "data" / f"{split}.parquet")
        d["split"] = split
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["stars"] = df["label"].astype(int) + 1
    df = df[df["text"].str.contains(GADGET, na=False)].copy()
    df["sentiment"] = pd.cut(df["stars"], [0, 2, 3, 5], labels=["negative", "neutral", "positive"]).astype(str)
    return df


def sentiment_model(df: pd.DataFrame) -> dict:
    tr, te = df[df.split == "train"], df[df.split == "test"]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True, stop_words=None)
    Xtr, Xte = vec.fit_transform(tr.text), vec.transform(te.text)
    out = {"n_train": int(len(tr)), "n_test": int(len(te))}

    base = DummyClassifier(strategy="most_frequent").fit(Xtr, tr.sentiment)
    out["baseline_majority"] = {"accuracy": accuracy_score(te.sentiment, base.predict(Xte)),
                                "macro_f1": f1_score(te.sentiment, base.predict(Xte), average="macro")}
    clf = LogisticRegression(max_iter=2000, C=4, class_weight="balanced").fit(Xtr, tr.sentiment)
    pred = clf.predict(Xte)
    labels = ["negative", "neutral", "positive"]
    out["sentiment_model"] = {
        "accuracy": accuracy_score(te.sentiment, pred),
        "macro_f1": f1_score(te.sentiment, pred, average="macro"),
        "f1_by_class": dict(zip(labels, f1_score(te.sentiment, pred, average=None, labels=labels).tolist())),
        "confusion_matrix": {"labels": labels, "matrix": confusion_matrix(te.sentiment, pred, labels=labels).tolist()},
    }
    # star rating (1-5) regression-by-classification
    star = LogisticRegression(max_iter=2000, C=4).fit(Xtr, tr.stars)
    proba = star.predict_proba(Xte)
    expected = proba @ star.classes_
    out["star_model"] = {
        "mae_stars": mean_absolute_error(te.stars, expected),
        "baseline_mae_predict_mean": mean_absolute_error(te.stars, np.full(len(te), tr.stars.mean())),
        "within_one_star": float(np.mean(np.abs(np.rint(expected) - te.stars) <= 1)),
    }
    # most telling terms
    names = np.array(vec.get_feature_names_out())
    rows = []
    for k, lab in enumerate(clf.classes_):
        top = np.argsort(clf.coef_[k])[::-1][:15]
        rows += [{"sentiment": lab, "rank": r + 1, "term": names[i], "weight": round(float(clf.coef_[k][i]), 3)} for r, i in enumerate(top)]
    pd.DataFrame(rows).to_csv(RES / "top_terms.csv", index=False)
    return out


def aspects(df: pd.DataFrame) -> pd.DataFrame:
    neg, pos = df.stars <= 2, df.stars >= 4
    rows = []
    for name, pat in ASPECTS.items():
        hit = df.text.str.contains(pat, flags=re.I, regex=True)
        rows.append({
            "aspect": name,
            "mention_rate": hit.mean(),
            "avg_stars_when_mentioned": df.loc[hit, "stars"].mean(),
            "share_of_negative_reviews": hit[neg].mean(),
            "share_of_positive_reviews": hit[pos].mean(),
            "negativity_lift": hit[neg].mean() / max(hit[pos].mean(), 1e-9),
            "one_star_share": (df.loc[hit, "stars"] == 1).mean(),
        })
    a = pd.DataFrame(rows).sort_values("negativity_lift", ascending=False)
    a.round(3).to_csv(RES / "aspects.csv", index=False)
    return a


def bar_chart(a: pd.DataFrame, path: Path) -> None:
    """Horizontal bars of negativity lift, drawn with Pillow (no plotting library needed)."""
    W, H, pad_l, pad_r, top, row = 1200, 760, 300, 120, 130, 58
    im = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(im)

    def font(size, bold=False):
        for f in (["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]):
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                continue
        return ImageFont.load_default()

    d.text((40, 30), "What drives bad gadget reviews?", fill="#0F2A44", font=font(34, True))
    d.text((40, 78), "How much more often each topic appears in 1-2 star reviews than in 4-5 star reviews", fill="#5B6776", font=font(20))
    vmax = max(a.negativity_lift.max(), 1.0) * 1.08
    x0 = pad_l
    x1 = W - pad_r
    ref = x0 + (x1 - x0) * (1 / vmax)
    for i, r in enumerate(a.itertuples()):
        y = top + i * row
        L = x0 + (x1 - x0) * (r.negativity_lift / vmax)
        col = "#E07A1F" if r.negativity_lift >= 1.5 else ("#9AA5B1" if r.negativity_lift >= 1 else "#2A9D8F")
        d.text((40, y + 8), r.aspect, fill="#1F2933", font=font(22))
        d.rounded_rectangle([x0, y + 6, L, y + row - 14], radius=6, fill=col)
        d.text((L + 10, y + 8), f"{r.negativity_lift:.1f}×", fill="#1F2933", font=font(22, True))
    d.line([ref, top - 6, ref, top + len(a) * row - 8], fill="#0F2A44", width=2)
    d.text((ref + 6, top + len(a) * row - 4), "1× = equally common", fill="#5B6776", font=font(17))
    im.save(path, optimize=True)


def main() -> None:
    RES.mkdir(exist_ok=True)
    IMG.mkdir(exist_ok=True)
    df = load()
    print(f"gadget reviews: {len(df):,} (train {sum(df.split == 'train'):,}, test {sum(df.split == 'test'):,})")
    print(df.stars.value_counts().sort_index().to_dict())
    m = sentiment_model(df)
    m["n_reviews"] = int(len(df))
    m["star_distribution"] = {int(k): int(v) for k, v in df.stars.value_counts().sort_index().items()}
    a = aspects(df)
    (RES / "metrics.json").write_text(json.dumps(m, indent=2, default=float), encoding="utf-8")
    bar_chart(a, IMG / "complaint-drivers.png")
    print(json.dumps({k: m[k] for k in ("baseline_majority", "sentiment_model", "star_model")}, indent=1, default=float))
    print(a.round(3).to_string(index=False))
    print(pd.read_csv(RES / "top_terms.csv").groupby("sentiment").head(8).to_string(index=False))


if __name__ == "__main__":
    main()
