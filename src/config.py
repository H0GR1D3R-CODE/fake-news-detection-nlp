"""
Central configuration for the fake news detection project.

Everything that we might want to tweak while experimenting lives here so we
don't have to hunt through the other modules.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------- paths ----

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"

TRUE_CSV = DATA_DIR / "True.csv"
FAKE_CSV = DATA_DIR / "Fake.csv"

CORPUS_CACHE = ARTIFACT_DIR / "corpus_cache.joblib"
VECTORISER_FILE = MODEL_DIR / "feature_pipeline.joblib"
METRICS_FILE = ARTIFACT_DIR / "metrics.json"
DATASET_STATS_FILE = ARTIFACT_DIR / "dataset_stats.json"
GAP_FILE = ARTIFACT_DIR / "gap_analysis.json"
SAMPLE_ARTICLES_FILE = ARTIFACT_DIR / "sample_articles.json"

# Best-effort: these directories already exist wherever the trained
# artifacts ship from. Creating them is only needed for a fresh local
# checkout running setup_data.py/train.py, and must not crash the app on
# a read-only deployment filesystem (e.g. serverless hosts).
for _d in (DATA_DIR, ARTIFACT_DIR, MODEL_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

# -------------------------------------------------------------- dataset ----

# Mirror of the Kaggle "Fake and Real News Dataset" (ISOT, University of
# Victoria). Same two CSVs, but reachable without a Kaggle login which makes
# the setup script a lot less painful for anyone marking this.
DATASET_MIRROR = "https://huggingface.co/datasets/genesisqu/fake-real-news/resolve/main/"
KAGGLE_PAGE = "https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset"

EXPECTED_REAL_ROWS = 21417
EXPECTED_FAKE_ROWS = 23481
EXPECTED_TOTAL = EXPECTED_REAL_ROWS + EXPECTED_FAKE_ROWS   # 44,898

LABEL_REAL = 0
LABEL_FAKE = 1
LABEL_NAMES = {LABEL_REAL: "REAL", LABEL_FAKE: "FAKE"}

# --------------------------------------------------------- preprocessing ----

# "lemma", "stem" or "both".  The proposal asks for stemming *and*
# lemmatisation; we run both in the trace shown in the UI but only one of them
# feeds the vectoriser, because chaining them tends to mangle words.
NORMALISATION = "lemma"

MIN_TOKEN_LENGTH = 2
MAX_TRACE_TOKENS = 400        # cap on tokens sent to the browser per stage

# ------------------------------------------------------------- features ----

WORD_TFIDF = dict(
    ngram_range=(1, 2),
    max_features=60_000,
    min_df=3,
    sublinear_tf=True,
)

CHAR_TFIDF = dict(
    analyzer="char_wb",
    ngram_range=(3, 5),
    max_features=40_000,
    min_df=5,
    sublinear_tf=True,
)

# Character n-grams over full articles is extremely slow, and the signal we
# want (writing style) is already visible in the opening paragraphs.
CHAR_TRUNCATE = 1_500

LSA_COMPONENTS = 200

# --------------------------------------------------------------- models ----

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

LOGREG_PARAMS = dict(C=4.0, max_iter=2000, solver="liblinear")
SVM_PARAMS = dict(C=1.0, max_iter=5000, dual=True)
RF_PARAMS = dict(
    n_estimators=300,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=RANDOM_STATE,
)

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Support Vector Machine",
    "random_forest": "Random Forest",
    "ensemble": "Soft-Voting Ensemble",
}

# Model used for the token-level explanation in the web app. Has to be one of
# the linear ones -- we need coefficients to attribute a score to each word.
EXPLAINER_MODEL = "logistic_regression"

# ---------------------------------------------------------------- server ----

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", 5000))

PROJECT_TITLE = "Fake News Detection using Natural Language Processing and Machine Learning"
STUDENT_NAME = "Nebin Stanly"
STUDENT_REG = "2443142"
GROUP_MEMBER = "Don Pradeep"
GROUP_MEMBER_REG = "2443117"
DEPARTMENT = "Department of Computer Science"
UNIVERSITY = "Christ University, Yeshwanthpur Campus"
FACULTY = "Krishna Presannakumar"
SUBJECT = "Natural Language Processing"
SUBJECT_CODE = "BCA305B-5"
