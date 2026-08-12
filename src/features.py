"""
Step 5 of the proposed methodology - Feature Extraction.

The proposal specifies TF-IDF, which is the backbone here. On top of that we
add three extra blocks aimed squarely at Research Gap 1 (limited contextual
understanding):

  word TF-IDF   unigrams + bigrams        the proposal's core representation
  char TF-IDF   char_wb 3-5 grams         writing style, spelling, punctuation habits
  LSA           200-dim SVD of the above  latent semantics, not just keyword counts
  stylometry    14 hand-built features    tone, readability, sensationalism

Everything is glued together with scipy.sparse.hstack rather than a
FeatureUnion. It is a few more lines, but each block stays inspectable, which
makes the ablation study in gaps.py a one-line change.
"""

from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler

from . import config
from .preprocessing import get_stopwords


SENTENCE_END = re.compile(r"[.!?]+")
WORD_RE = re.compile(r"[A-Za-z']+")
VOWEL_GROUP = re.compile(r"[aeiouy]+")

# Phrases that turn up constantly in low-credibility headlines. Cheap, but they
# carry real signal and they are easy to justify in a viva.
CLICKBAIT = (
    "breaking", "shocking", "you won't believe", "wake up", "the truth about",
    "exposed", "busted", "destroys", "slams", "obliterates", "epic",
    "must see", "watch:", "just in", "bombshell", "outrageous", "insane",
    "unbelievable", "here's why", "what happened next", "hoax", "scandal",
)

STYLO_NAMES = [
    "exclamation_density",
    "question_density",
    "allcaps_word_ratio",
    "uppercase_char_ratio",
    "avg_word_length",
    "avg_sentence_length",
    "type_token_ratio",
    "digit_ratio",
    "quote_density",
    "first_person_ratio",
    "stopword_ratio",
    "punctuation_ratio",
    "clickbait_hits",
    "flesch_reading_ease",
]

FIRST_PERSON = {"i", "me", "my", "mine", "we", "us", "our", "ours"}


def _syllables(word: str) -> int:
    """Rough syllable count - good enough for a readability score."""
    groups = VOWEL_GROUP.findall(word.lower())
    count = len(groups)
    if word.lower().endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def stylometric_vector(text: str) -> list[float]:
    """The 14 surface features, computed on the *raw* article.

    They have to run before cleaning, otherwise the capitals and punctuation we
    are measuring have already been stripped out.
    """
    text = str(text)
    chars = len(text) or 1
    words = WORD_RE.findall(text)
    n_words = len(words) or 1
    lowered = [w.lower() for w in words]

    sentences = [s for s in SENTENCE_END.split(text) if s.strip()]
    n_sentences = len(sentences) or 1

    stops = get_stopwords()
    lowered_text = text.lower()

    syllable_total = sum(_syllables(w) for w in words)
    flesch = (
        206.835
        - 1.015 * (n_words / n_sentences)
        - 84.6 * (syllable_total / n_words)
    )

    return [
        text.count("!") / n_words * 100,
        text.count("?") / n_words * 100,
        sum(1 for w in words if w.isupper() and len(w) > 1) / n_words,
        sum(1 for c in text if c.isupper()) / chars,
        sum(len(w) for w in words) / n_words,
        n_words / n_sentences,
        len(set(lowered)) / n_words,
        sum(1 for c in text if c.isdigit()) / chars,
        (text.count('"') + text.count("'")) / n_words * 100,
        sum(1 for w in lowered if w in FIRST_PERSON) / n_words,
        sum(1 for w in lowered if w in stops) / n_words,
        sum(1 for c in text if c in ".,;:!?-()[]{}") / chars,
        sum(lowered_text.count(p) for p in CLICKBAIT) / n_words * 100,
        max(min(flesch, 120.0), -50.0) / 100.0,      # squash into a sane range
    ]


def stylometric_matrix(texts) -> np.ndarray:
    return np.asarray([stylometric_vector(t) for t in texts], dtype=np.float64)


class FeatureBuilder:
    """Fits and applies the four feature blocks.

    Kept deliberately explicit instead of wrapping it in a sklearn Pipeline, so
    that individual blocks can be switched off for the ablation study.
    """

    def __init__(self, use_word=True, use_char=True, use_lsa=True, use_stylo=True,
                 verbose=True):
        self.use_word = use_word
        self.use_char = use_char
        self.use_lsa = use_lsa
        self.use_stylo = use_stylo
        self.verbose = verbose

        self.word_vec: TfidfVectorizer | None = None
        self.char_vec: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.dense_scaler: MaxAbsScaler | None = None
        self.block_sizes: dict[str, int] = {}

    # ------------------------------------------------------------------ fit --

    def fit_transform(self, raw_texts, normalised_texts):
        blocks, dense_parts = [], []

        word_matrix = None
        if self.use_word or self.use_lsa:
            self._log("  word TF-IDF (1-2 grams) ...")
            self.word_vec = TfidfVectorizer(**config.WORD_TFIDF)
            word_matrix = self.word_vec.fit_transform(normalised_texts)
            self._log(f"    -> {word_matrix.shape[1]:,} terms")

        if self.use_word:
            blocks.append(word_matrix)
            self.block_sizes["word_tfidf"] = word_matrix.shape[1]

        if self.use_char:
            self._log("  char TF-IDF (3-5 grams) ...")
            self.char_vec = TfidfVectorizer(**config.CHAR_TFIDF)
            char_matrix = self.char_vec.fit_transform(self._truncate(raw_texts))
            blocks.append(char_matrix)
            self.block_sizes["char_tfidf"] = char_matrix.shape[1]
            self._log(f"    -> {char_matrix.shape[1]:,} n-grams")

        if self.use_lsa:
            self._log(f"  LSA ({config.LSA_COMPONENTS} components) ...")
            self.svd = TruncatedSVD(
                n_components=config.LSA_COMPONENTS,
                random_state=config.RANDOM_STATE,
            )
            dense_parts.append(self.svd.fit_transform(word_matrix))
            self.block_sizes["lsa"] = config.LSA_COMPONENTS
            var = float(self.svd.explained_variance_ratio_.sum())
            self._log(f"    -> {var:.1%} of variance retained")

        if self.use_stylo:
            self._log("  stylometric features ...")
            dense_parts.append(stylometric_matrix(raw_texts))
            self.block_sizes["stylometric"] = len(STYLO_NAMES)

        if dense_parts:
            dense = np.hstack(dense_parts)
            self.dense_scaler = MaxAbsScaler()
            dense = self.dense_scaler.fit_transform(dense)
            self._dense_width = dense.shape[1]
            blocks.append(sparse.csr_matrix(dense))
        else:
            self._dense_width = 0

        matrix = sparse.hstack(blocks, format="csr")
        self._log(f"  final matrix: {matrix.shape[0]:,} x {matrix.shape[1]:,}")
        return matrix

    def transform(self, raw_texts, normalised_texts):
        blocks, dense_parts = [], []

        word_matrix = None
        if self.word_vec is not None:
            word_matrix = self.word_vec.transform(normalised_texts)
        if self.use_word:
            blocks.append(word_matrix)

        if self.char_vec is not None:
            blocks.append(self.char_vec.transform(self._truncate(raw_texts)))

        if self.svd is not None:
            dense_parts.append(self.svd.transform(word_matrix))

        if self.use_stylo:
            dense_parts.append(stylometric_matrix(raw_texts))

        if dense_parts:
            dense = self.dense_scaler.transform(np.hstack(dense_parts))
            blocks.append(sparse.csr_matrix(dense))

        return sparse.hstack(blocks, format="csr")

    # --------------------------------------------------------------- views --

    def dense_view(self, raw_texts, normalised_texts) -> np.ndarray:
        """LSA + stylometric only.

        Random Forest on 100k sparse TF-IDF columns is painfully slow and does
        not actually help, so the forest is trained on this compact dense view
        instead. Documented in the report as a deliberate trade-off.
        """
        parts = []
        if self.svd is not None:
            parts.append(self.svd.transform(self.word_vec.transform(normalised_texts)))
        if self.use_stylo:
            parts.append(stylometric_matrix(raw_texts))
        if not parts:
            raise RuntimeError("dense_view needs the LSA or stylometric block enabled")
        return self.dense_scaler.transform(np.hstack(parts))

    def feature_names(self) -> list[str]:
        """Names lined up with the columns of transform(), for the explainer."""
        names: list[str] = []
        if self.use_word and self.word_vec is not None:
            names.extend(self.word_vec.get_feature_names_out().tolist())
        if self.char_vec is not None:
            names.extend(
                f"char:{n}" for n in self.char_vec.get_feature_names_out()
            )
        if self.svd is not None:
            names.extend(f"lsa_{i:03d}" for i in range(config.LSA_COMPONENTS))
        if self.use_stylo:
            names.extend(f"stylo:{n}" for n in STYLO_NAMES)
        return names

    def word_slice(self) -> slice:
        """Column range covered by the word TF-IDF block."""
        if not self.use_word or self.word_vec is None:
            return slice(0, 0)
        return slice(0, self.block_sizes["word_tfidf"])

    def describe(self) -> dict:
        return {
            "blocks": dict(self.block_sizes),
            "total_features": int(sum(self.block_sizes.values())),
            "lsa_variance": (
                round(float(self.svd.explained_variance_ratio_.sum()), 4)
                if self.svd is not None else None
            ),
        }

    # -------------------------------------------------------------- helpers --

    @staticmethod
    def _truncate(texts):
        limit = config.CHAR_TRUNCATE
        return [str(t)[:limit] for t in texts]

    def _log(self, message):
        if self.verbose:
            print(message)
