# Fake News Detection using Natural Language Processing and Machine Learning

ESE-2 implementation for BCA305B-5 (Natural Language Processing).

**Nebin Stanly** (2443142) & **Don Pradeep** (2443117)
Department of Computer Science, Christ University, Yeshwanthpur Campus
Submitted to: Krishna Presannakumar

Base paper: S. Gilda, *"Evaluating Machine Learning Algorithms for Fake News Detection,"*
IEEE Conference Proceedings, 2017.

---

## What this is

An end-to-end system that classifies a news article as genuine or fake. It implements the
eight-step methodology proposed in ESE-1 — data collection, preprocessing, tokenization,
stemming/lemmatization, TF-IDF feature extraction, model training (Logistic Regression,
SVM, Random Forest), classification and evaluation — and ships with a web dashboard that
shows every stage running on real input, not a mock-up.

It also runs four experiments targeting the two research gaps identified in the literature
review (limited contextual understanding, and poor generalisation across domains). Results
are in [Results](#results) below.

## Setup

Requires Python 3.10+.

```bash
pip install scikit-learn nltk joblib scipy reportlab pygments flask numpy pandas matplotlib
python setup_data.py     # downloads the ~113 MB dataset (Kaggle "Fake and Real News", ISOT)
python train.py          # runs the full pipeline, ~15-20 min on a laptop CPU
python app.py             # http://127.0.0.1:5000
```

`capture_screenshots.py` and PDF page-rendering during development additionally need
`pip install playwright pymupdf` plus a system install of Microsoft Edge (used via
Playwright's `channel="msedge"`, so no separate browser download is required). Neither is
needed just to run the dashboard itself.

`train.py --quick` runs on a 10,000-article subsample for a fast sanity check (a few minutes).

To rebuild the submission PDFs after retraining:

```bash
python make_diagrams.py       # regenerates the two architecture diagrams (static; rarely needed)
python capture_screenshots.py # re-captures the 6 dashboard screenshots (needs app.py running)
python make_pdf.py             # code + console output + results tables  -> ..._ESE2_Code.pdf
python make_pdf.py --report    # full academic report with narrative      -> ..._ESE2_Report.pdf
```

Both PDFs are assembled entirely from the project itself — source files read off disk,
console transcripts from `artifacts/logs/`, dashboard screenshots from
`artifacts/screenshots/`, and every number in every table pulled from
`artifacts/metrics.json` / `gap_analysis.json` / `dataset_stats.json`. Nothing is typed in
by hand, so re-running `train.py` and then `make_pdf.py` can never leave the document out of
step with the code.

## Project layout

```
setup_data.py       dataset download and verification
train.py             pipeline driver
app.py               Flask server and API
make_pdf.py          submission PDF generator (code listing and full report modes)
make_diagrams.py     generates the two architecture diagrams used in the report
capture_screenshots.py  captures the 6 dashboard screenshots used in the report
src/
  config.py          paths, hyperparameters, project metadata
  data_loader.py      Step 1 - Data Collection
  preprocessing.py    Steps 2-4 - Preprocessing, Tokenization, Stemming & Lemmatization
  features.py         Step 5 - Feature Extraction (TF-IDF, LSA, stylometry)
  models.py            Steps 6-7 - Model Training and Classification
  evaluate.py          Step 8 - Performance Evaluation
  explain.py           token-level explanations
  gaps.py              research gap experiments
  inference.py         runtime prediction service used by app.py
templates/, static/    the dashboard
```

## Dataset

Kaggle "Fake and Real News Dataset" (ISOT, University of Victoria) — 44,898 articles with
`title`, `text`, `subject`, `date` fields, as specified in the proposal. `setup_data.py`
downloads it from a public mirror so no Kaggle account is required, and verifies the row
counts against the numbers quoted in ESE-1. After removing empty bodies and exact
duplicates, 38,658 articles remain and are used for training.

## Results

Full run on all 38,658 articles (30,926 train / 7,732 held-out test), 100,214 combined
feature dimensions.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 99.61% | 99.83% | 99.31% | 99.57% | 0.9996 |
| **Support Vector Machine** | **99.75%** | 99.86% | 99.60% | **99.73%** | 0.9997 |
| Random Forest | 96.68% | 97.62% | 94.96% | 96.27% | 0.9956 |
| Soft-Voting Ensemble | 99.65% | 99.80% | 99.43% | 99.61% | 0.9998 |

5-fold stratified cross validation (Logistic Regression): **99.63% ± 0.10%**.

SVM is the strongest model, consistent with the base paper's finding that SVM outperforms
the other classifiers it tested.

### Research gap findings

**Gap 1 — contextual understanding.** Word TF-IDF alone (the base paper's representation)
reaches 98.47% accuracy on a 15,000-article sample. Adding character n-grams, LSA semantic
vectors and stylometric features lifts this to 99.43% — a real, if modest, improvement from
representing more than keyword frequency.

**Gap 2a — source leakage.** 99.17% of genuine articles in this dataset carry a Reuters wire
dateline (`"WASHINGTON (Reuters) -"`); only 0.06% of fake articles do. Stripping that marker
before training drops accuracy from 99.43% to 99.07% — a real but modest 0.36-point cost,
meaning most of the model's signal is genuine linguistic content rather than the publisher's
house style.

**Gap 2b — temporal generalisation.** Training on articles up to 17 October 2017 and testing
on everything published after actually held up fine here (99.30% vs. 99.03% on a matched
random split) — this dataset doesn't show a temporal generalisation problem, an honest
negative result worth reporting alongside the positive ones.

**Gap 2c — domain transfer.** Withholding an entire subject category from training and
testing only on it: recall on `worldnews`, `News` and `politics` stays above 88%, but recall
on `politicsNews` collapses to **45.45%** when it's held out entirely. Mean recall across the
four held-out subjects is 80.96%. This is the clearest evidence in the whole study for the
cross-domain generalisation gap identified in the literature review.

## Notes on scope

- Random Forest is trained on a compact dense feature view (LSA + stylometric features)
  rather than the full ~100k-dimension sparse TF-IDF matrix, for tractable training time.
  This is a deliberate engineering trade-off, documented in `src/features.py`.
- NLTK's stopword list, tokenizer and WordNet lemmatiser are used when available, with a
  pure-Python fallback for each so the pipeline still runs offline or on a machine where the
  corpora cannot be downloaded (`src/preprocessing.py`).
