"""
Token level explanations - the practical answer to Research Gap 1.

A verdict on its own is not much use to a fact checker. For a linear model the
decision is just a weighted sum, so we can pull the sum apart term by term:

    contribution(t) = tfidf(t) * coefficient(t)

Positive contributions push the article towards FAKE, negative towards REAL.
Mapping those back onto the words the user actually typed is what lets the web
app highlight the evidence instead of only showing a number.
"""

from __future__ import annotations

import re

import numpy as np

from . import config
from .preprocessing import lemmatise_tokens, stem_tokens


WORD_SPAN = re.compile(r"[A-Za-z][A-Za-z'-]*")


class Explainer:
    """Attributes a model's decision to individual TF-IDF terms."""

    def __init__(self, builder, model):
        self.builder = builder
        self.model = model
        self.coefficients = model.coefficients
        if self.coefficients is None:
            raise ValueError(
                f"{model.name} is not a linear model - no coefficients to explain with"
            )
        self.word_slice = builder.word_slice()
        self.vocabulary = builder.word_vec.vocabulary_ if builder.word_vec else {}

    # ----------------------------------------------------------- term level --

    def term_contributions(self, raw_text: str, normalised: str, top_k: int = 20):
        """Rank the TF-IDF terms by how much they moved the decision."""
        if not self.vocabulary:
            return []

        row = self.builder.word_vec.transform([normalised])
        _, columns = row.nonzero()
        values = row.data
        weights = self.coefficients[self.word_slice]

        scored = []
        for col, tfidf in zip(columns, values):
            if col >= len(weights):
                continue
            contribution = float(tfidf) * float(weights[col])
            if abs(contribution) < 1e-6:
                continue
            scored.append(
                {
                    "term": self.builder.word_vec.get_feature_names_out()[col],
                    "tfidf": round(float(tfidf), 4),
                    "weight": round(float(weights[col]), 4),
                    "contribution": round(contribution, 5),
                    "direction": "fake" if contribution > 0 else "real",
                }
            )

        scored.sort(key=lambda d: abs(d["contribution"]), reverse=True)
        return scored[:top_k]

    # ------------------------------------------------------- document level --

    def highlight(self, raw_text: str, contributions, limit: int = 1200):
        """Split the original text into spans tagged with their contribution.

        The vectoriser works on lemmatised text, so a term like "protester" has
        to be traced back to whatever the user actually wrote ("protesters").
        We build a lookup keyed on both the lemma and the stem of each surface
        word, which catches almost everything in practice.
        """
        lookup = {}
        for item in contributions:
            term = item["term"]
            if " " in term:            # bigrams cannot be highlighted per-word
                continue
            lookup[term] = item

        spans = []
        cursor = 0
        text = raw_text[:limit]

        for match in WORD_SPAN.finditer(text):
            word = match.group(0)
            key = self._match_key(word, lookup)
            if key is None:
                continue

            if match.start() > cursor:
                spans.append({"t": text[cursor:match.start()]})

            item = lookup[key]
            spans.append(
                {
                    "t": word,
                    "d": item["direction"],
                    "w": item["contribution"],
                }
            )
            cursor = match.end()

        if cursor < len(text):
            spans.append({"t": text[cursor:]})
        if len(raw_text) > limit:
            spans.append({"t": " ..."})

        return spans

    @staticmethod
    def _match_key(word: str, lookup: dict):
        lowered = word.lower()
        if lowered in lookup:
            return lowered
        lemma = lemmatise_tokens([lowered])[0]
        if lemma in lookup:
            return lemma
        stem = stem_tokens([lowered])[0]
        if stem in lookup:
            return stem
        return None

    # ---------------------------------------------------------- global view --

    def global_terms(self, k: int = 40) -> dict:
        """Strongest terms overall, independent of any particular article."""
        weights = self.coefficients[self.word_slice]
        names = self.builder.word_vec.get_feature_names_out()
        order = np.argsort(weights)

        return {
            "fake": [
                {"term": str(names[i]), "weight": round(float(weights[i]), 4)}
                for i in order[-k:][::-1]
            ],
            "real": [
                {"term": str(names[i]), "weight": round(float(weights[i]), 4)}
                for i in order[:k]
            ],
        }


def summarise_signals(contributions) -> dict:
    """Small roll-up shown next to the verdict in the UI."""
    fake_side = [c for c in contributions if c["contribution"] > 0]
    real_side = [c for c in contributions if c["contribution"] < 0]
    total = sum(abs(c["contribution"]) for c in contributions) or 1.0

    return {
        "fake_pull": round(sum(c["contribution"] for c in fake_side) / total * 100, 1),
        "real_pull": round(abs(sum(c["contribution"] for c in real_side)) / total * 100, 1),
        "top_fake": [c["term"] for c in fake_side[:6]],
        "top_real": [c["term"] for c in real_side[:6]],
        "explainer": config.MODEL_LABELS.get(
            config.EXPLAINER_MODEL, config.EXPLAINER_MODEL
        ),
    }
