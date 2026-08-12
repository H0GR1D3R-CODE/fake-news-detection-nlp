"""
Runtime prediction service used by the Flask app.

Loads the trained pipeline once and turns a block of text into everything the
dashboard shows: the verdict, each model's vote, the stage-by-stage pipeline
trace and the token level evidence.
"""

from __future__ import annotations

import json
import time

from . import config
from .explain import Explainer, summarise_signals
from .models import VotingEnsemble, load_models
from .preprocessing import preprocess


class DetectionService:
    """Holds the loaded models. One instance per process is plenty."""

    def __init__(self):
        self.builder, self.models = load_models()
        self.ensemble = VotingEnsemble(self.models)
        self.by_name = {m.name: m for m in self.models}

        explain_with = self.by_name.get(config.EXPLAINER_MODEL) or self.models[0]
        try:
            self.explainer = Explainer(self.builder, explain_with)
        except ValueError:
            self.explainer = None

        self.metrics = self._read(config.METRICS_FILE)
        self.dataset_stats = self._read(config.DATASET_STATS_FILE)
        self.gap_analysis = self._read(config.GAP_FILE)

    @staticmethod
    def _read(path):
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    # ------------------------------------------------------------ analyse --

    def analyse(self, text: str, want_trace: bool = True) -> dict:
        started = time.perf_counter()
        text = (text or "").strip()
        if not text:
            raise ValueError("No text supplied")

        trace = preprocess(text, trace=True)
        normalised = trace["normalised"]

        if not normalised:
            raise ValueError(
                "Nothing usable left after preprocessing - the text is too "
                "short or contains no English words."
            )

        X = self.builder.transform([text], [normalised])
        D = self.builder.dense_view([text], [normalised])

        votes = []
        for model in self.models:
            probability = float(model.predict_proba(X, D)[0])
            votes.append(
                {
                    "name": model.name,
                    "label": model.label,
                    "fake_probability": round(probability, 4),
                    "verdict": "FAKE" if probability >= 0.5 else "REAL",
                    "confidence": round(max(probability, 1 - probability) * 100, 1),
                }
            )

        final_probability = float(self.ensemble.predict_proba(X, D)[0])
        verdict = "FAKE" if final_probability >= 0.5 else "REAL"
        confidence = max(final_probability, 1 - final_probability) * 100

        agreement = len({v["verdict"] for v in votes}) == 1

        payload = {
            "verdict": verdict,
            "fake_probability": round(final_probability, 4),
            "confidence": round(confidence, 1),
            "agreement": agreement,
            "votes": votes,
            "word_count": trace["raw_words"],
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        }

        if self.explainer is not None:
            contributions = self.explainer.term_contributions(text, normalised, top_k=24)
            payload["signals"] = contributions
            payload["summary"] = summarise_signals(contributions)
            payload["highlight"] = self.explainer.highlight(text, contributions)

        if want_trace:
            payload["pipeline"] = self._build_trace(trace, payload)

        return payload

    def analyse_many(self, texts) -> list[dict]:
        """Batch mode. Skips the trace and highlighting, which dominate the cost."""
        rows = []
        for i, text in enumerate(texts):
            try:
                result = self.analyse(text, want_trace=False)
                rows.append(
                    {
                        "index": i,
                        "preview": text.strip()[:140],
                        "verdict": result["verdict"],
                        "confidence": result["confidence"],
                        "fake_probability": result["fake_probability"],
                        "agreement": result["agreement"],
                    }
                )
            except ValueError as exc:
                rows.append(
                    {
                        "index": i,
                        "preview": str(text).strip()[:140],
                        "verdict": "SKIPPED",
                        "error": str(exc),
                    }
                )
        return rows

    # -------------------------------------------------------------- trace --

    def _build_trace(self, trace, result) -> list[dict]:
        """The eight methodology steps, each with the real intermediate output."""
        signals = result.get("signals", [])
        blocks = self.builder.describe()["blocks"]

        return [
            {
                "step": 1,
                "title": "Data Collection",
                "detail": "Article received and staged for analysis",
                "stat": f"{trace['raw_words']:,} words / {trace['raw_chars']:,} characters",
                "body": trace["raw"][:900],
                "kind": "text",
            },
            {
                "step": 2,
                "title": "Data Preprocessing",
                "detail": "Lowercased, URLs and HTML stripped, punctuation and symbols removed",
                "stat": f"{trace['raw_chars'] - trace['cleaned_chars']:,} characters removed",
                "body": trace["cleaned"][:900],
                "kind": "text",
            },
            {
                "step": 3,
                "title": "Tokenization",
                "detail": f"Split into word tokens using {trace['backend']['tokenizer']}",
                "stat": f"{trace['token_count']:,} tokens",
                "tokens": trace["tokens"][:80],
                "kind": "tokens",
            },
            {
                "step": 4,
                "title": "Stop-word Removal, Stemming & Lemmatization",
                "detail": (
                    f"{trace['stopwords_removed']:,} stop words dropped, then "
                    f"Porter stemming and {trace['backend']['lemmatizer']} lemmatization"
                ),
                "stat": f"{trace['final_count']:,} tokens / {trace['vocabulary_size']:,} unique",
                "pairs": [
                    {"from": a, "stem": b, "lemma": c}
                    for a, b, c in zip(
                        trace["filtered"][:40], trace["stemmed"][:40], trace["lemmas"][:40]
                    )
                    if a != c or a != b
                ][:24],
                "kind": "pairs",
            },
            {
                "step": 5,
                "title": "Feature Extraction",
                "detail": "TF-IDF (word + character n-grams), LSA semantics, stylometry",
                "stat": f"{sum(blocks.values()):,} feature dimensions",
                "blocks": blocks,
                "terms": [
                    {"term": s["term"], "value": s["tfidf"]}
                    for s in sorted(signals, key=lambda d: -d["tfidf"])[:14]
                ],
                "kind": "features",
            },
            {
                "step": 6,
                "title": "Model Training",
                "detail": "Pre-trained Logistic Regression, SVM and Random Forest",
                "stat": f"{len(self.models)} classifiers loaded",
                "votes": result["votes"],
                "kind": "votes",
            },
            {
                "step": 7,
                "title": "Classification",
                "detail": "Soft-voting over the three calibrated classifiers",
                "stat": f"{result['verdict']} at {result['confidence']}% confidence",
                "verdict": result["verdict"],
                "probability": result["fake_probability"],
                "kind": "verdict",
            },
            {
                "step": 8,
                "title": "Performance Evaluation",
                "detail": "Held-out test scores for the model that produced this verdict",
                "stat": (
                    f"{self.metrics['best_accuracy'] * 100:.2f}% accuracy on "
                    f"{self.metrics['test_size']:,} unseen articles"
                    if self.metrics else "run train.py to populate"
                ),
                "metrics": self.metrics["models"] if self.metrics else [],
                "kind": "metrics",
            },
        ]

    # ------------------------------------------------------------- status --

    def status(self) -> dict:
        return {
            "ready": True,
            "models": [m.label for m in self.models],
            "features": self.builder.describe(),
            "explainer": self.explainer.model.label if self.explainer else None,
            "trained_on": self.metrics.get("articles") if self.metrics else None,
            "accuracy": self.metrics.get("best_accuracy") if self.metrics else None,
            "f1": self.metrics.get("best_f1") if self.metrics else None,
            "generated": self.metrics.get("generated") if self.metrics else None,
        }
