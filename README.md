# 📰 AI Fake News Detector

A machine-learning system that classifies news headlines/articles as **REAL** or **FAKE** using
**TF-IDF** text features and linear classifiers, with an interactive **Streamlit** web demo.

---

## 1. Dataset

Two public datasets are **combined** into a single corpus (all files in `data/`):

| Source | File(s) | Rows | Columns | Original labels |
|--------|---------|-----:|---------|-----------------|
| ISOT Fake and Real News | `Fake.csv`, `True.csv` | 23,481 + 21,417 | `title, text, subject, date` | file name (Fake / True) |
| WELFake | `WELFake_Dataset.csv` | 72,134 | `(index), title, text, label` | `1` = Fake, `0` = Real* |

\*WELFake's label convention is described inconsistently online. `train.py` checks it from the
data (Reuters wire stories must be real) and remaps everything to one target:
**`0` = Fake, `1` = Real**.

### Preprocessing
1. Load all three CSVs and give them the unified binary target (`0` = Fake, `1` = Real).
2. Handle missing values (558 missing titles, 39 missing texts): missing parts become empty strings.
3. Combine `title + text` into one `content` field and normalize whitespace.
4. **Leakage removal:** strip the Reuters dateline (e.g. `WASHINGTON (Reuters) -`) found almost
   only in real articles. Without this the model can "cheat" by learning the word *Reuters*.
5. Remove empty articles, articles that appear with contradicting labels, and **duplicates**.
   WELFake re-uses many ISOT articles and has internal copies, so 117,032 rows become
   **63,673 unique articles** (28,884 Fake / 34,789 Real). This stops copies of an article
   from ending up in both the train and test sets.
6. Stratified **80 / 20 train/test split** with `random_state=42` (50,938 train / 12,735 test).

Single-dataset training is still available: `--dataset isot` or `--dataset welfake`.

## 2. Architecture

```mermaid
flowchart LR
    A["Raw article (title + text)"] --> B["Cleaning<br/>missing values, dateline, duplicates"]
    B --> C["TfidfVectorizer<br/>stop_words='english', max_df=0.7"]
    C --> D1["LogisticRegression<br/>max_iter=1000"]
    C --> D2["PassiveAggressiveClassifier<br/>max_iter=50"]
    D1 --> E["Compare on test set<br/>(weighted F1)"]
    D2 --> E
    E --> F["Best model saved<br/>model.joblib + vectorizer.joblib"]
    F --> G["Streamlit app<br/>REAL / FAKE + confidence"]
```

- **TF-IDF** turns each article into a sparse vector of word weights (216,877-term vocabulary).
  Common English stop words are removed, and terms found in more than 70% of documents are ignored.
- **Logistic Regression** is a probabilistic linear classifier, so it gives calibrated class probabilities.
- **Passive Aggressive Classifier** is an online, margin-based linear classifier. It leaves the
  weights alone when a prediction is correct ("passive") and corrects them hard when it is wrong
  ("aggressive"). It works well on large, sparse text data.
- The model with the higher weighted F1 score on the test set is saved automatically.

## 3. Evaluation Results (test set, 12,735 articles)

| Model | Accuracy | Precision | Recall | F1-score |
|-------|---------:|----------:|-------:|---------:|
| Logistic Regression | 0.9388 | 0.9388 | 0.9388 | 0.9387 |
| **Passive Aggressive Classifier** ✅ | **0.9392** | **0.9392** | **0.9392** | **0.9392** |

Per-class results for the best model (Passive Aggressive):

| Class | Precision | Recall | F1-score | Support |
|-------|----------:|-------:|---------:|--------:|
| Fake | 0.9377 | 0.9276 | 0.9326 | 5,777 |
| Real | 0.9405 | 0.9488 | 0.9446 | 6,958 |

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

Both classifiers reach about **94% accuracy** and are almost tied. With the best model, 418 fake
articles were labelled real and 356 real articles were labelled fake, out of 12,735. Full numbers
are written to `metrics.json` on every training run.

**Why this is lower than ISOT alone (≈98.6%):** ISOT's fake and real articles come from very
different sources, so their writing styles are easy to tell apart. WELFake mixes in four more news
sources with more varied writing, so the combined task is harder. It is also a more honest
estimate of how the model does on unfamiliar news.

## 4. Project Structure

```
├── data/                  # Fake.csv, True.csv, WELFake_Dataset.csv
├── train.py               # preprocessing, training, evaluation, artifact export
├── app.py                 # Streamlit web demo
├── model.joblib           # best trained classifier (generated)
├── vectorizer.joblib      # fitted TF-IDF vectorizer (generated)
├── confusion_matrix.png   # 300-DPI confusion matrix (generated)
├── metrics.json           # evaluation summary (generated)
├── requirements.txt
└── README.md
```

## 5. How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train both models, print reports, save model/vectorizer/confusion matrix
#    (default: combines ISOT + WELFake)
python train.py
#    (optional) train on a single dataset instead:
python train.py --dataset isot
python train.py --dataset welfake

# 3. Launch the web demo (opens http://localhost:8501)
streamlit run app.py
```

In the app, paste a headline or article (or click **Sample Fake** / **Sample Real**), then click
**Check News**. The result card shows **REAL NEWS** or **FAKE NEWS** with a confidence score.

> **Confidence score:** Logistic Regression reports `predict_proba`. Passive Aggressive has no
> probabilities, so its decision margin is passed through a sigmoid to get a 50–100% confidence value.

## 6. Limitations
- The model learns writing style and vocabulary, mostly from 2016–2018 English-language news. It
  does **not** check facts, so it can be wrong on new topics, other domains, or very short inputs.
- Accuracy on outside news is likely to be lower than the test score, because the test set comes
  from the same sources as the training data.
- `PassiveAggressiveClassifier` is deprecated in scikit-learn 1.8+ (it still works), so
  `requirements.txt` pins `scikit-learn<1.10`.
