"""
Runs the whole pipeline end to end and writes everything the web app needs.

    python train.py              full dataset
    python train.py --quick      10,000 article smoke test
    python train.py --no-gaps    skip the research gap experiments
    python train.py --no-cv      skip cross validation

Outputs land in artifacts/:
    models/*.joblib        trained estimators + the fitted feature pipeline
    metrics.json           Step 8 results, curves, confusion matrices
    dataset_stats.json     figures for the Dataset Explorer page
    gap_analysis.json      research gap experiment results
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from src import config, evaluate, gaps
from src.data_loader import dateline_share, load_dataset
from src.explain import Explainer
from src.features import FeatureBuilder
from src.models import VotingEnsemble, build_models, save_models
from src.preprocessing import backend_status, preprocess_corpus


def banner(text: str) -> None:
    print("\n" + "=" * 70)
    print(f" {text}")
    print("=" * 70)


def get_corpus(df, use_cache=True):
    """Preprocess every article, caching the result.

    Steps 2-4 take a few minutes over 38k articles and the output never changes,
    so it is worth keeping on disk between runs.
    """
    cache = config.CORPUS_CACHE
    # The key has to include the backend: if NLTK's WordNet corpus becomes
    # available between runs the lemmas change, and silently reusing the old
    # ones would train the model on text that no longer matches the pipeline.
    key = {
        "rows": len(df),
        "mode": config.NORMALISATION,
        "backend": backend_status(),
    }

    if use_cache and cache.exists():
        payload = joblib.load(cache)
        if all(payload.get(k) == v for k, v in key.items()):
            print(f"  reusing cached corpus ({len(df):,} documents)")
            return payload["normalised"]
        print("  cache is stale, rebuilding")

    normalised = preprocess_corpus(df["content"].tolist())
    joblib.dump({**key, "normalised": normalised}, cache, compress=3)
    return normalised


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the fake news detector")
    parser.add_argument("--quick", action="store_true",
                        help="use a 10,000 article subsample")
    parser.add_argument("--no-gaps", action="store_true",
                        help="skip the research gap experiments")
    parser.add_argument("--no-cv", action="store_true",
                        help="skip cross validation")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore the preprocessing cache")
    args = parser.parse_args()

    started = time.perf_counter()

    banner("FAKE NEWS DETECTION - TRAINING PIPELINE")
    print(f" started : {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f" python  : {platform.python_version()} on {platform.system()}")
    print(f" mode    : {'quick (10k sample)' if args.quick else 'full dataset'}")

    # ------------------------------------------------ Step 1: collection ----
    banner("STEP 1  Data Collection")
    df = load_dataset()

    if args.quick:
        df, _ = train_test_split(
            df, train_size=10_000, stratify=df["label"],
            random_state=config.RANDOM_STATE,
        )
        df = df.reset_index(drop=True)
        print(f"  quick mode: sampled down to {len(df):,} articles")

    share = dateline_share(df)
    print(f"  Reuters marker: REAL {share['REAL']}% / FAKE {share['FAKE']}%")

    # ------------------------------------- Steps 2-4: text normalisation ----
    banner("STEPS 2-4  Preprocessing, Tokenization, Stemming & Lemmatization")
    backend = backend_status()
    print(f"  tokenizer  : {backend['tokenizer']}")
    print(f"  stop words : {backend['stopwords']}")
    print(f"  lemmatizer : {backend['lemmatizer']}")

    normalised = get_corpus(df, use_cache=not args.fresh)

    sample_before = df["content"].iloc[0][:110].replace("\n", " ")
    sample_after = normalised[0][:110]
    print(f"\n  before : {sample_before} ...")
    print(f"  after  : {sample_after} ...")

    # -------------------------------------- Step 5: feature extraction ----
    banner("STEP 5  Feature Extraction")
    y = df["label"].to_numpy()

    idx_train, idx_test = train_test_split(
        np.arange(len(df)),
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    raw = df["content"].tolist()
    raw_train = [raw[i] for i in idx_train]
    raw_test = [raw[i] for i in idx_test]
    norm_train = [normalised[i] for i in idx_train]
    norm_test = [normalised[i] for i in idx_test]
    y_train, y_test = y[idx_train], y[idx_test]

    print(f"  train / test : {len(idx_train):,} / {len(idx_test):,}")

    builder = FeatureBuilder()
    X_train = builder.fit_transform(raw_train, norm_train)
    X_test = builder.transform(raw_test, norm_test)

    D_train = builder.dense_view(raw_train, norm_train)
    D_test = builder.dense_view(raw_test, norm_test)
    print(f"  dense view for Random Forest: {D_train.shape[1]} columns")

    # ---------------------------------- Steps 6-7: training + inference ----
    banner("STEPS 6-7  Model Training and Classification")
    models = build_models()
    for model in models:
        print(f"  training {model.label} ...")
        model.fit(X_train, D_train, y_train)
        print(f"    done in {model.train_seconds}s")

    ensemble = VotingEnsemble(models)

    # ------------------------------------------------- Step 8: evaluation ----
    banner("STEP 8  Performance Evaluation")
    results = []
    for model in models:
        pred = model.predict(X_test, D_test)
        prob = model.predict_proba(X_test, D_test)
        results.append(
            evaluate.score_model(
                model.name, model.label, y_test, pred, prob, model.train_seconds
            )
        )

    ens_prob = ensemble.predict_proba(X_test, D_test)
    results.append(
        evaluate.score_model(
            ensemble.name, ensemble.label, y_test,
            (ens_prob >= 0.5).astype(int), ens_prob,
        )
    )
    evaluate.print_table(results)

    # cross validation on the logistic regression (cheapest of the three)
    cv = None
    if not args.no_cv:
        print(f"\n  {config.CV_FOLDS}-fold cross validation (Logistic Regression)")
        from src.models import NewsClassifier
        from sklearn.linear_model import LogisticRegression

        def factory():
            return NewsClassifier(
                "logistic_regression",
                LogisticRegression(random_state=config.RANDOM_STATE,
                                   **config.LOGREG_PARAMS),
            )

        X_all = builder.transform(raw, normalised)
        D_all = builder.dense_view(raw, normalised)
        cv = evaluate.cross_validate(factory, X_all, D_all, y)
        print(f"    mean {cv['mean']:.4f} (+/- {cv['std']:.4f})")

    # ------------------------------------------------------- persistence ----
    banner("SAVING ARTIFACTS")
    save_models(models, builder)

    explainer = Explainer(builder, models[0])
    top_terms = explainer.global_terms(k=30)

    best = max(results, key=lambda r: r["f1"])
    metrics = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "mode": "quick" if args.quick else "full",
        "articles": int(len(df)),
        "train_size": int(len(idx_train)),
        "test_size": int(len(idx_test)),
        "features": builder.describe(),
        "preprocessing": backend,
        "models": results,
        "best_model": best["name"],
        "best_accuracy": best["accuracy"],
        "best_f1": best["f1"],
        "cross_validation": cv,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
        },
    }
    evaluate.write_json(config.METRICS_FILE, metrics)

    stats = evaluate.dataset_statistics(df, top_terms)
    stats["dateline_share"] = share
    evaluate.write_json(config.DATASET_STATS_FILE, stats)

    # ------------------------------------------------------ gap analysis ----
    if not args.no_gaps:
        banner("RESEARCH GAP EXPERIMENTS")
        gap_payload = gaps.run_all(df, normalised)
        evaluate.write_json(config.GAP_FILE, gap_payload)

    elapsed = time.perf_counter() - started
    banner("DONE")
    print(f" best model : {best['label']}")
    print(f" accuracy   : {best['accuracy']:.4f}")
    print(f" F1 score   : {best['f1']:.4f}")
    print(f" total time : {elapsed / 60:.1f} min")
    print("\n Start the dashboard with:  python app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
