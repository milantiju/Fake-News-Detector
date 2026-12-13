"""
AI Fake News Detector - training pipeline.

Loads the fake-news dataset from ./data, cleans it, builds a TF-IDF feature
space, trains Logistic Regression and Passive Aggressive classifiers, compares
them, and saves the best model + vectorizer + a confusion-matrix figure.

Usage:
    python train.py                     # auto: combine ISOT + WELFake when both exist
    python train.py --dataset combined  # Fake.csv + True.csv + WELFake_Dataset.csv
    python train.py --dataset isot      # Fake.csv + True.csv only
    python train.py --dataset welfake  # force WELFake_Dataset.csv
"""

import argparse
import json
import re
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend: no GUI window needed to save figures
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# PassiveAggressiveClassifier is flagged as deprecated in recent scikit-learn
# releases (still fully functional); silence that notice to keep output clean.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "model.joblib"
VECTORIZER_PATH = ROOT / "vectorizer.joblib"
CM_PATH = ROOT / "confusion_matrix.png"
METRICS_PATH = ROOT / "metrics.json"

LABEL_NAMES = ["Fake", "Real"]  # 0 = Fake, 1 = Real
RANDOM_STATE = 42

# Reuters dateline at the start of real articles, e.g. "WASHINGTON (Reuters) - ".
# It appears almost only in the "real" class, so leaving it in lets the model
# cheat. We strip it so the classifier learns from the actual content.
REUTERS_DATELINE = re.compile(r"^.{0,120}?\(Reuters\)\s*-\s*", flags=re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_isot() -> pd.DataFrame:
    """Fake.csv + True.csv (ISOT dataset). Columns: title, text, subject, date."""
    fake = pd.read_csv(DATA_DIR / "Fake.csv")
    real = pd.read_csv(DATA_DIR / "True.csv")
    print(f"  Fake.csv columns: {list(fake.columns)}  rows={len(fake):,}")
    print(f"  True.csv columns: {list(real.columns)}  rows={len(real):,}")
    fake["label"] = 0
    real["label"] = 1
    return pd.concat([fake, real], ignore_index=True)


def load_welfake() -> pd.DataFrame:
    """WELFake_Dataset.csv. Columns: (index), title, text, label."""
    df = pd.read_csv(DATA_DIR / "WELFake_Dataset.csv")
    print(f"  WELFake_Dataset.csv columns: {list(df.columns)}  rows={len(df):,}")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    # The published label convention for WELFake is inconsistent between
    # sources, so verify it from the data: Reuters wire stories are real news.
    is_reuters = df["text"].fillna("").str.contains(r"\(Reuters\)", regex=True)
    reuters_label = df.loc[is_reuters, "label"].mode()[0]
    if reuters_label == 0:
        print("  Detected WELFake convention 0=Real/1=Fake -> remapping to 0=Fake/1=Real")
        df["label"] = 1 - df["label"]
    else:
        print("  Detected WELFake convention 0=Fake/1=Real (no remap needed)")
    return df


def load_dataset(choice: str) -> tuple[pd.DataFrame, str]:
    has_isot = (DATA_DIR / "Fake.csv").exists() and (DATA_DIR / "True.csv").exists()
    has_welfake = (DATA_DIR / "WELFake_Dataset.csv").exists()

    if choice == "auto":
        choice = ("combined" if has_isot and has_welfake
                  else "isot" if has_isot else "welfake" if has_welfake else "")
    if choice == "combined" and has_isot and has_welfake:
        isot, welfake = load_isot(), load_welfake()
        print(f"  Combined: ISOT={len(isot):,} + WELFake={len(welfake):,} rows "
              "(cross-dataset duplicates removed during preprocessing)")
        cols = ["title", "text", "label"]
        return (pd.concat([isot[cols], welfake[cols]], ignore_index=True),
                "ISOT (Fake.csv + True.csv) + WELFake (WELFake_Dataset.csv), combined")
    if choice == "isot" and has_isot:
        return load_isot(), "ISOT Fake and Real News (Fake.csv + True.csv)"
    if choice == "welfake" and has_welfake:
        return load_welfake(), "WELFake (WELFake_Dataset.csv)"
    raise FileNotFoundError(
        f"No usable dataset found in {DATA_DIR}. Expected Fake.csv + True.csv "
        "or WELFake_Dataset.csv."
    )


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    print(f"\n  Missing values before cleaning:\n{df[['title', 'text', 'label']].isna().sum().to_string()}")

    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)

    # Combine title + text (missing parts become empty strings).
    title = df["title"].fillna("").astype(str)
    text = df["text"].fillna("").astype(str).str.replace(REUTERS_DATELINE, "", regex=True)
    df["content"] = (title + " " + text).str.replace(r"\s+", " ", regex=True).str.strip()

    # Drop empty articles, articles that appear with contradicting labels, and
    # duplicates (copies could otherwise leak across the train/test split).
    df = df[df["content"].str.len() > 0]
    conflicting = df.groupby("content")["label"].transform("nunique") > 1
    df = df[~conflicting]
    df = df.drop_duplicates(subset="content")

    print(f"  Dropped {conflicting.sum():,} rows whose text appears with both labels")
    print(f"  Rows: {n0:,} -> {len(df):,} after removing empty/conflicting/duplicate articles")
    counts = df["label"].value_counts().sort_index()
    print(f"  Class balance: Fake(0)={counts.get(0, 0):,}  Real(1)={counts.get(1, 0):,}")
    return df[["content", "label"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def evaluate(name, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    print("\n" + "=" * 64)
    print(f"  {name}")
    print("=" * 64)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES, digits=4))
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted"),
        "recall": recall_score(y_test, y_pred, average="weighted"),
        "f1": f1_score(y_test, y_pred, average="weighted"),
        "y_pred": y_pred,
    }


def save_confusion_matrix(y_test, y_pred, title: str) -> None:
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES).plot(
        ax=ax, cmap="Blues", values_format=",d", colorbar=True
    )
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label", fontsize=11)
    fig.tight_layout()
    fig.savefig(CM_PATH, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fake news detector.")
    parser.add_argument("--dataset", choices=["auto", "combined", "isot", "welfake"], default="auto")
    args = parser.parse_args()

    print("[1/5] Loading dataset ...")
    raw, dataset_name = load_dataset(args.dataset)
    print(f"  Using: {dataset_name}")

    print("\n[2/5] Preprocessing ...")
    df = preprocess(raw)

    print("\n[3/5] Splitting 80/20 (random_state=42) and fitting TF-IDF ...")
    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        df["content"], df["label"], test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
    )
    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
    X_train = vectorizer.fit_transform(X_train_txt)
    X_test = vectorizer.transform(X_test_txt)
    print(f"  Train={X_train.shape[0]:,}  Test={X_test.shape[0]:,}  Vocabulary={X_train.shape[1]:,}")

    print("\n[4/5] Training models ...")
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Passive Aggressive Classifier": PassiveAggressiveClassifier(
            max_iter=50, random_state=RANDOM_STATE
        ),
    }
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append(evaluate(name, model, X_test, y_test) | {"estimator": model})

    best = max(results, key=lambda r: r["f1"])

    print("\n" + "=" * 64)
    print("  Model comparison (weighted averages on test set)")
    print("=" * 64)
    print(f"{'Model':<32}{'Accuracy':>9}{'Precision':>11}{'Recall':>9}{'F1':>9}")
    for r in results:
        mark = "  <- best" if r is best else ""
        print(f"{r['model']:<32}{r['accuracy']:>9.4f}{r['precision']:>11.4f}"
              f"{r['recall']:>9.4f}{r['f1']:>9.4f}{mark}")

    print("\n[5/5] Saving artifacts ...")
    joblib.dump(best["estimator"], MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    save_confusion_matrix(y_test, best["y_pred"], f"Confusion Matrix - {best['model']}")
    METRICS_PATH.write_text(json.dumps({
        "dataset": dataset_name,
        "train_size": int(X_train.shape[0]),
        "test_size": int(X_test.shape[0]),
        "vocabulary_size": int(X_train.shape[1]),
        "best_model": best["model"],
        "results": [{k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in r.items() if k in ("model", "accuracy", "precision", "recall", "f1")}
                    for r in results],
    }, indent=2))
    for p in (MODEL_PATH, VECTORIZER_PATH, CM_PATH, METRICS_PATH):
        print(f"  saved {p.name}")
    print(f"\nDone. Best model: {best['model']} (F1={best['f1']:.4f})")


if __name__ == "__main__":
    main()
