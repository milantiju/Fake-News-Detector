"""
AI Fake News Detector - Streamlit web demo.

Run:  streamlit run app.py
"""

import json
import math
import warnings
from pathlib import Path

import joblib
import streamlit as st

# PassiveAggressiveClassifier is flagged as deprecated in recent scikit-learn
# releases (still fully functional); hide that notice when unpickling the model.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"
VECTORIZER_PATH = ROOT / "vectorizer.joblib"
METRICS_PATH = ROOT / "metrics.json"

SAMPLES = {
    "fake": (
        "BREAKING: Obama Secretly Signs Executive Order Banning The Pledge Of Allegiance "
        "In All Schools! Patriots are OUTRAGED after a leaked memo revealed that Barack Obama "
        "quietly signed an order to ban the Pledge of Allegiance nationwide. The mainstream "
        "media is refusing to cover this shocking story. Share this before it gets deleted! "
        "Hillary and her liberal cronies are behind it, sources say. WATCH the video they "
        "don't want you to see!"
    ),
    "real": (
        "Senate passes bill to fund government through December. The U.S. Senate on Thursday "
        "approved a stopgap spending bill to keep the federal government funded through "
        "mid-December, sending the measure to the House of Representatives. The legislation "
        "passed by a vote of 72 to 25. Senate Majority Leader said in a statement that lawmakers "
        "would continue negotiations on a longer-term budget agreement, while officials said "
        "the measure also includes funding for disaster relief."
    ),
}

st.set_page_config(page_title="AI Fake News Detector", page_icon="📰", layout="centered")

st.markdown(
    """
    <style>
      .block-container {max-width: 820px; padding-top: 2.5rem;}
      .hero h1 {font-size: 2.3rem; margin-bottom: .2rem;}
      .hero p  {color: #6b7280; margin-top: 0;}
      .result-card {border-radius: 16px; padding: 1.6rem 1.8rem; margin-top: 1.2rem;
                    color: #fff; box-shadow: 0 10px 25px rgba(0,0,0,.12);}
      .result-card.real {background: linear-gradient(135deg, #059669, #10b981);}
      .result-card.fake {background: linear-gradient(135deg, #b91c1c, #ef4444);}
      .result-card .label {font-size: 2rem; font-weight: 800; letter-spacing: .04em;}
      .result-card .conf  {font-size: 1.05rem; opacity: .95; margin-top: .25rem;}
      .bar {height: 10px; background: rgba(255,255,255,.3); border-radius: 99px; margin-top: .8rem;}
      .bar > div {height: 100%; background: #fff; border-radius: 99px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)


def predict(text: str, model, vectorizer) -> tuple[int, float]:
    """Return (label, confidence) where label 0 = Fake, 1 = Real."""
    X = vectorizer.transform([text])
    label = int(model.predict(X)[0])
    if hasattr(model, "predict_proba"):
        confidence = float(model.predict_proba(X)[0][label])
    else:  # e.g. PassiveAggressiveClassifier: squash the margin into (0.5, 1)
        margin = float(model.decision_function(X)[0])
        confidence = 1.0 / (1.0 + math.exp(-abs(margin)))
    return label, confidence


model, vectorizer = load_artifacts()

st.markdown(
    '<div class="hero"><h1>📰 AI Fake News Detector</h1>'
    "<p>TF-IDF features + a linear classifier trained on thousands of labelled news articles.</p></div>",
    unsafe_allow_html=True,
)

if model is None:
    st.error("Model files not found. Run `python train.py` first to create "
             "`model.joblib` and `vectorizer.joblib`.")
    st.stop()

if "news_text" not in st.session_state:
    st.session_state.news_text = ""


def use_sample(kind: str) -> None:
    st.session_state.news_text = SAMPLES[kind]


st.text_area(
    "Paste a news headline or article",
    key="news_text",
    height=220,
    placeholder="e.g. Government announces new infrastructure spending plan ...",
)

c1, c2, c3 = st.columns([1.3, 1, 1])
check = c1.button("🔍 Check News", type="primary", width="stretch")
c2.button("🧪 Sample Fake", on_click=use_sample, args=("fake",), width="stretch")
c3.button("✅ Sample Real", on_click=use_sample, args=("real",), width="stretch")

if check:
    text = st.session_state.news_text.strip()
    if len(text) < 10:
        st.warning("Please enter a headline or article (at least a few words).")
    else:
        label, conf = predict(text, model, vectorizer)
        kind = "real" if label == 1 else "fake"
        title = "✅ REAL NEWS" if label == 1 else "🚨 FAKE NEWS"
        st.markdown(
            f'<div class="result-card {kind}"><div class="label">{title}</div>'
            f'<div class="conf">Confidence: <b>{conf:.1%}</b></div>'
            f'<div class="bar"><div style="width:{conf * 100:.1f}%"></div></div></div>',
            unsafe_allow_html=True,
        )
        if len(text.split()) < 15:
            st.caption("ℹ️ Short inputs give the model little context — full articles are more reliable.")

with st.sidebar:
    st.header("About the model")
    st.write(f"**Classifier:** {type(model).__name__}")
    st.write(f"**Vocabulary size:** {len(vectorizer.vocabulary_):,} terms")
    if METRICS_PATH.exists():
        m = json.loads(METRICS_PATH.read_text())
        st.write(f"**Dataset:** {m['dataset']}")
        for r in m["results"]:
            st.metric(r["model"], f"{r['accuracy']:.2%}", help="Test-set accuracy")
    st.caption("Predictions reflect patterns in the training data and are not a "
               "substitute for fact-checking.")
