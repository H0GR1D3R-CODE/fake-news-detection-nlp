"""
Experiments for the two research gaps identified in the ESE-1 proposal.

Gap 1 - Limited contextual understanding
    Ablation over the four feature blocks. If bigrams, character n-grams, LSA
    and stylometry really do add context beyond bag-of-words, the accuracy
    should move when we switch them off.

Gap 2 - Poor generalisation across domains
    Three probes:
      a) source leakage  - 99% of the genuine articles in this dataset are
                           Reuters wire copy and open with "(Reuters) -".
                           A classifier can score almost perfectly by spotting
                           the news agency rather than the journalism. We strip
                           it and re-measure.
      b) temporal split  - train on older articles, test on newer ones.
      c) held-out domain - drop one `subject` from training entirely and see
                           whether the model still recognises it.

Everything here runs on a stratified subsample; the point is the *difference*
between conditions, and a full 38k run per condition would take far too long to
be useful during development.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

from . import config
from .data_loader import remove_source_artifacts
from .features import FeatureBuilder
from .preprocessing import preprocess_corpus


SAMPLE_SIZE = 15_000


def _subsample(df, size=SAMPLE_SIZE, seed=config.RANDOM_STATE):
    if len(df) <= size:
        return df.reset_index(drop=True)
    sample, _ = train_test_split(
        df,
        train_size=size,
        stratify=df["label"],
        random_state=seed,
    )
    return sample.reset_index(drop=True)


def _quick_fit(raw_train, norm_train, y_train, raw_test, norm_test, y_test, **blocks):
    """Fit one logistic regression under a given feature configuration."""
    builder = FeatureBuilder(verbose=False, **blocks)
    X_train = builder.fit_transform(raw_train, norm_train)
    X_test = builder.transform(raw_test, norm_test)

    model = LogisticRegression(random_state=config.RANDOM_STATE, **config.LOGREG_PARAMS)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "features": int(X_train.shape[1]),
    }


# ------------------------------------------------------------------ Gap 1 ----

def feature_ablation(df, normalised, verbose=True) -> dict:
    """Turn the context-oriented feature blocks on one at a time."""
    if verbose:
        print("\n  Gap 1 - feature ablation")

    sample = _subsample(df.assign(_norm=normalised))
    raw = sample["content"].tolist()
    norm = sample["_norm"].tolist()
    y = sample["label"].to_numpy()

    raw_tr, raw_te, norm_tr, norm_te, y_tr, y_te = train_test_split(
        raw, norm, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    conditions = [
        ("Word TF-IDF only (base paper)",
         dict(use_word=True, use_char=False, use_lsa=False, use_stylo=False)),
        ("+ character n-grams",
         dict(use_word=True, use_char=True, use_lsa=False, use_stylo=False)),
        ("+ LSA semantic vectors",
         dict(use_word=True, use_char=True, use_lsa=True, use_stylo=False)),
        ("+ stylometric features (full)",
         dict(use_word=True, use_char=True, use_lsa=True, use_stylo=True)),
    ]

    rows = []
    baseline = None
    for label, blocks in conditions:
        result = _quick_fit(raw_tr, norm_tr, y_tr, raw_te, norm_te, y_te, **blocks)
        if baseline is None:
            baseline = result["accuracy"]
        result["condition"] = label
        result["delta"] = round(result["accuracy"] - baseline, 4)
        rows.append(result)
        if verbose:
            print(
                f"    {label:<32} acc={result['accuracy']:.4f} "
                f"f1={result['f1']:.4f}  ({result['features']:,} features)"
            )

    return {
        "sample_size": len(sample),
        "conditions": rows,
        "gain": round(rows[-1]["accuracy"] - rows[0]["accuracy"], 4),
    }


# ---------------------------------------------------------------- Gap 2a ----

def source_leakage(df, verbose=True) -> dict:
    """Measure how much of the score comes from the Reuters dateline."""
    if verbose:
        print("\n  Gap 2a - source leakage audit")

    sample = _subsample(df)

    marker = sample["text"].str.contains(r"\(\s*Reuters\s*\)", case=False, na=False)
    share = {
        "REAL": round(float(marker[sample["label"] == config.LABEL_REAL].mean()) * 100, 2),
        "FAKE": round(float(marker[sample["label"] == config.LABEL_FAKE].mean()) * 100, 2),
    }
    if verbose:
        print(f"    marker present: REAL {share['REAL']}%, FAKE {share['FAKE']}%")

    results = {}
    for condition, strip in (("with_artifacts", False), ("stripped", True)):
        content = sample["content"]
        if strip:
            content = (
                sample["title"].str.strip() + " "
                + sample["text"].map(remove_source_artifacts)
            ).str.strip()

        raw = content.tolist()
        norm = preprocess_corpus(raw, show_progress=False)
        y = sample["label"].to_numpy()

        raw_tr, raw_te, norm_tr, norm_te, y_tr, y_te = train_test_split(
            raw, norm, y,
            test_size=config.TEST_SIZE,
            stratify=y,
            random_state=config.RANDOM_STATE,
        )
        results[condition] = _quick_fit(
            raw_tr, norm_tr, y_tr, raw_te, norm_te, y_te,
            use_word=True, use_char=True, use_lsa=True, use_stylo=True,
        )
        if verbose:
            print(f"    {condition:<16} acc={results[condition]['accuracy']:.4f}")

    drop = round(
        results["with_artifacts"]["accuracy"] - results["stripped"]["accuracy"], 4
    )
    return {
        "sample_size": len(sample),
        "marker_share": share,
        "with_artifacts": results["with_artifacts"],
        "stripped": results["stripped"],
        "accuracy_drop": drop,
    }


# ---------------------------------------------------------------- Gap 2b ----

def temporal_split(df, normalised, verbose=True) -> dict:
    """Train on older articles, test on newer ones."""
    if verbose:
        print("\n  Gap 2b - temporal generalisation")

    work = df.assign(_norm=normalised)
    work["_date"] = pd.to_datetime(work["date"], errors="coerce", format="mixed")
    work = work.dropna(subset=["_date"])

    if len(work) < 2000:
        return {"available": False, "reason": "too few parseable dates"}

    work = _subsample(work).sort_values("_date").reset_index(drop=True)
    cutoff = work["_date"].quantile(0.8)
    train = work[work["_date"] <= cutoff]
    test = work[work["_date"] > cutoff]

    if test["label"].nunique() < 2 or len(test) < 200:
        return {"available": False, "reason": "later period is single-class"}

    chrono = _quick_fit(
        train["content"].tolist(), train["_norm"].tolist(), train["label"].to_numpy(),
        test["content"].tolist(), test["_norm"].tolist(), test["label"].to_numpy(),
        use_word=True, use_char=True, use_lsa=True, use_stylo=True,
    )

    # Same data, same split sizes, but shuffled - the control condition.
    raw_tr, raw_te, norm_tr, norm_te, y_tr, y_te = train_test_split(
        work["content"].tolist(), work["_norm"].tolist(), work["label"].to_numpy(),
        test_size=len(test) / len(work),
        stratify=work["label"].to_numpy(),
        random_state=config.RANDOM_STATE,
    )
    random_split = _quick_fit(
        raw_tr, norm_tr, y_tr, raw_te, norm_te, y_te,
        use_word=True, use_char=True, use_lsa=True, use_stylo=True,
    )

    if verbose:
        print(f"    random split      acc={random_split['accuracy']:.4f}")
        print(f"    chronological     acc={chrono['accuracy']:.4f}")

    return {
        "available": True,
        "cutoff": str(cutoff.date()),
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "random_split": random_split,
        "chronological": chrono,
        "accuracy_drop": round(random_split["accuracy"] - chrono["accuracy"], 4),
    }


# ---------------------------------------------------------------- Gap 2c ----

def held_out_domain(df, normalised, verbose=True) -> dict:
    """Remove one subject from training, then test only on that subject.

    Worth being upfront about a quirk of this dataset: `subject` and `label` are
    coupled (every politicsNews item is real, every left-news item is fake), so
    a held-out subject contains a single class. Accuracy would be meaningless
    here, so we report recall on that class instead - i.e. does the model still
    recognise a domain it has never been trained on?
    """
    if verbose:
        print("\n  Gap 2c - held-out domain transfer")

    work = _subsample(df.assign(_norm=normalised))
    subjects = [
        s for s, n in work["subject"].value_counts().items() if n >= 400
    ]

    rows = []
    for subject in subjects:
        holdout = work[work["subject"] == subject]
        train = work[work["subject"] != subject]
        if train["label"].nunique() < 2 or len(holdout) < 100:
            continue

        true_label = int(holdout["label"].mode().iloc[0])
        result = _quick_fit(
            train["content"].tolist(), train["_norm"].tolist(),
            train["label"].to_numpy(),
            holdout["content"].tolist(), holdout["_norm"].tolist(),
            holdout["label"].to_numpy(),
            use_word=True, use_char=True, use_lsa=True, use_stylo=True,
        )

        builder_free_recall = recall_score(
            holdout["label"].to_numpy(),
            np.full(len(holdout), true_label),
            pos_label=true_label,
            zero_division=0,
        )
        rows.append(
            {
                "subject": subject,
                "articles": int(len(holdout)),
                "class": config.LABEL_NAMES[true_label],
                "recall": result["accuracy"],       # single-class -> accuracy == recall
                "majority_baseline": round(float(builder_free_recall), 4),
            }
        )
        if verbose:
            print(
                f"    {subject:<18} n={len(holdout):>5}  "
                f"{config.LABEL_NAMES[true_label]:<4} recall={result['accuracy']:.4f}"
            )

    scores = [r["recall"] for r in rows]
    return {
        "note": "subject and label are coupled in this dataset; recall on the "
                "held-out class is reported instead of accuracy",
        "domains": rows,
        "mean_recall": round(float(np.mean(scores)), 4) if scores else None,
        "worst": min(rows, key=lambda r: r["recall"]) if rows else None,
    }


# ------------------------------------------------------------------ driver ----

def run_all(df, normalised, verbose=True) -> dict:
    start = time.perf_counter()
    if verbose:
        print("\n[gap analysis]")

    payload = {
        "sample_size": min(SAMPLE_SIZE, len(df)),
        "gap1_contextual_understanding": feature_ablation(df, normalised, verbose),
        "gap2_source_leakage": source_leakage(df, verbose),
        "gap2_temporal": temporal_split(df, normalised, verbose),
        "gap2_domain_transfer": held_out_domain(df, normalised, verbose),
    }
    payload["elapsed_seconds"] = round(time.perf_counter() - start, 1)

    if verbose:
        print(f"\n  gap analysis finished in {payload['elapsed_seconds']}s")
    return payload
