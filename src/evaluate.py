"""
Step 8 of the proposed methodology - Performance Evaluation.

Computes the four metrics the proposal asks for (accuracy, precision, recall,
F1) plus ROC-AUC, confusion matrices, ROC / precision-recall curves and 5-fold
cross validation.

Curve data is written out as plain point arrays so the browser can draw its own
SVG charts. That keeps the front end free of any charting library, which in turn
means the dashboard works with no internet connection.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

from . import config


def _thin(xs, ys, points: int = 120):
    """Curves have thousands of points; the chart only needs a couple hundred."""
    if len(xs) <= points:
        return [[round(float(a), 5), round(float(b), 5)] for a, b in zip(xs, ys)]
    idx = np.linspace(0, len(xs) - 1, points).astype(int)
    return [[round(float(xs[i]), 5), round(float(ys[i]), 5)] for i in idx]


def score_model(name, label, y_true, y_pred, y_prob=None, train_seconds=0.0) -> dict:
    """All the numbers for one model, ready to be serialised."""
    result = {
        "name": name,
        "label": label,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "train_seconds": train_seconds,
    }

    cm = confusion_matrix(y_true, y_pred, labels=[config.LABEL_REAL, config.LABEL_FAKE])
    tn, fp, fn, tp = cm.ravel()
    result["confusion_matrix"] = [[int(tn), int(fp)], [int(fn), int(tp)]]
    result["true_negative"] = int(tn)
    result["false_positive"] = int(fp)
    result["false_negative"] = int(fn)
    result["true_positive"] = int(tp)
    result["specificity"] = round(float(tn / (tn + fp)) if (tn + fp) else 0.0, 4)

    if y_prob is not None:
        result["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        result["roc_curve"] = _thin(fpr, tpr)
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        result["pr_curve"] = _thin(rec, prec)

    return result


def cross_validate(model_factory, X_sparse, X_dense, y, folds=None, verbose=True):
    """Stratified k-fold, refitting from scratch on every fold."""
    folds = folds or config.CV_FOLDS
    splitter = StratifiedKFold(
        n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE
    )

    scores = []
    for i, (train_idx, test_idx) in enumerate(splitter.split(X_dense, y), start=1):
        model = model_factory()
        Xs_tr = X_sparse[train_idx] if X_sparse is not None else None
        Xs_te = X_sparse[test_idx] if X_sparse is not None else None
        model.fit(Xs_tr, X_dense[train_idx], y[train_idx])
        pred = model.predict(Xs_te, X_dense[test_idx])
        acc = float(accuracy_score(y[test_idx], pred))
        scores.append(round(acc, 4))
        if verbose:
            print(f"    fold {i}/{folds}: {acc:.4f}")

    return {
        "folds": scores,
        "mean": round(float(np.mean(scores)), 4),
        "std": round(float(np.std(scores)), 4),
    }


def top_discriminative_terms(coefficients, feature_names, word_slice, k=30) -> dict:
    """The words pushing hardest towards each class, from the linear weights."""
    if coefficients is None:
        return {"fake": [], "real": []}

    weights = coefficients[word_slice]
    names = feature_names[word_slice.start:word_slice.stop]
    if len(names) != len(weights):
        return {"fake": [], "real": []}

    order = np.argsort(weights)
    real_side = [
        {"term": names[i], "weight": round(float(weights[i]), 4)} for i in order[:k]
    ]
    fake_side = [
        {"term": names[i], "weight": round(float(weights[i]), 4)}
        for i in order[-k:][::-1]
    ]
    return {"fake": fake_side, "real": real_side}


def dataset_statistics(df, top_terms=None) -> dict:
    """Everything the Dataset Explorer section of the dashboard needs."""
    counts = df["label"].value_counts().to_dict()
    real = int(counts.get(config.LABEL_REAL, 0))
    fake = int(counts.get(config.LABEL_FAKE, 0))

    subjects = Counter()
    for subject, label in zip(df["subject"].fillna("unknown"), df["label"]):
        subjects[(str(subject), int(label))] += 1

    subject_rows = {}
    for (subject, label), n in subjects.items():
        row = subject_rows.setdefault(subject, {"subject": subject, "real": 0, "fake": 0})
        row["fake" if label == config.LABEL_FAKE else "real"] += n
    subject_list = sorted(
        subject_rows.values(), key=lambda r: r["real"] + r["fake"], reverse=True
    )

    # Word-count histogram, clipped so a few enormous outliers don't flatten it.
    lengths = df["word_count"].clip(upper=2000)
    hist_real, edges = np.histogram(
        lengths[df["label"] == config.LABEL_REAL], bins=30, range=(0, 2000)
    )
    hist_fake, _ = np.histogram(
        lengths[df["label"] == config.LABEL_FAKE], bins=30, range=(0, 2000)
    )

    return {
        "total": real + fake,
        "real": real,
        "fake": fake,
        "balance": round(fake / (real + fake) * 100, 2) if (real + fake) else 0,
        "subjects": subject_list,
        "length_bins": [int(e) for e in edges[:-1]],
        "length_real": [int(v) for v in hist_real],
        "length_fake": [int(v) for v in hist_fake],
        "avg_words_real": round(
            float(df.loc[df["label"] == config.LABEL_REAL, "word_count"].mean()), 1
        ),
        "avg_words_fake": round(
            float(df.loc[df["label"] == config.LABEL_FAKE, "word_count"].mean()), 1
        ),
        "top_terms": top_terms or {"fake": [], "real": []},
    }


def write_json(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    size = path.stat().st_size / 1024
    print(f"  wrote {path.name} ({size:.0f} KB)")


def print_table(results) -> None:
    """Console summary table - this is what gets pasted into the report."""
    head = f"{'Model':<26}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}{'ROC-AUC':>10}"
    print("\n" + head)
    print("-" * len(head))
    for r in results:
        auc = f"{r['roc_auc']:.4f}" if "roc_auc" in r else "    -   "
        print(
            f"{r['label']:<26}{r['accuracy']:>10.4f}{r['precision']:>11.4f}"
            f"{r['recall']:>9.4f}{r['f1']:>9.4f}{auc:>10}"
        )
    print("-" * len(head))
