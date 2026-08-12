"""
Step 1 of the proposed methodology - Data Collection.

Loads the ISOT "Fake and Real News" dataset (True.csv + Fake.csv), merges the
two files into a single labelled frame and does the basic sanity cleaning that
every downstream step assumes has already happened.
"""

from __future__ import annotations

import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

from . import config


# Reuters wire copy always opens with a dateline like
#   "WASHINGTON (Reuters) - The head of a conservative ..."
# Almost every genuine article in this dataset is Reuters, so this pattern is a
# dead giveaway for the label. gaps.py uses it for the leakage experiment.
DATELINE = re.compile(
    r"^\s*[A-Z][A-Za-z .,'/-]{0,40}\s*\(\s*Reuters\s*\)\s*[-–—]\s*"
)
AGENCY_MENTION = re.compile(r"\(\s*Reuters\s*\)", re.IGNORECASE)


def _progress(done: int, total: int, name: str) -> None:
    # Only animate on a real terminal. Redirected to a file, the carriage
    # returns would produce thousands of useless lines in the log.
    if not sys.stdout.isatty():
        return
    if total <= 0:
        sys.stdout.write(f"\r  {name}: {done / 1048576:6.1f} MB")
    else:
        pct = done / total
        bar = "#" * int(pct * 34)
        sys.stdout.write(
            f"\r  {name:<9} [{bar:<34}] {pct:5.1%}  {done / 1048576:6.1f} MB"
        )
    sys.stdout.flush()


def download_file(url: str, target: Path) -> None:
    """Stream a file to disk, printing a progress bar as we go."""
    tmp = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "nlp-ese2/1.0"})

    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        with open(tmp, "wb") as handle:
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                _progress(done, total, target.name)
    print(f"  {target.name:<9} {done / 1048576:.1f} MB downloaded")
    tmp.replace(target)


def ensure_dataset(force: bool = False) -> None:
    """Make sure True.csv and Fake.csv are sitting in data/."""
    for name, path in (("True.csv", config.TRUE_CSV), ("Fake.csv", config.FAKE_CSV)):
        if path.exists() and not force:
            size = path.stat().st_size / 1048576
            print(f"  {name:<9} already present ({size:.1f} MB) - skipping")
            continue
        print(f"  downloading {name} ...")
        download_file(config.DATASET_MIRROR + name, path)


def load_dataset(strip_source_artifacts: bool = False) -> pd.DataFrame:
    """
    Read both CSVs and return one frame with a `label` column.

    label 0 = REAL, 1 = FAKE (see config.LABEL_*).

    Set strip_source_artifacts=True to remove the Reuters datelines before the
    text is used. That is the de-biased view used in the Gap 2 experiment.
    """
    if not config.TRUE_CSV.exists() or not config.FAKE_CSV.exists():
        raise FileNotFoundError(
            "Dataset not found. Run `python setup_data.py` first "
            f"(or download it manually from {config.KAGGLE_PAGE})."
        )

    real = pd.read_csv(config.TRUE_CSV)
    fake = pd.read_csv(config.FAKE_CSV)

    real["label"] = config.LABEL_REAL
    fake["label"] = config.LABEL_FAKE

    df = pd.concat([real, fake], ignore_index=True)

    # A handful of rows have empty bodies or are byte-identical duplicates of
    # another row; both would inflate the accuracy for the wrong reasons.
    before = len(df)
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[df["text"].str.strip().str.len() > 0]
    df = df.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)
    removed = before - len(df)

    if strip_source_artifacts:
        df["text"] = df["text"].map(remove_source_artifacts)

    df["content"] = (df["title"].str.strip() + " " + df["text"].str.strip()).str.strip()
    df["word_count"] = df["content"].str.split().str.len()

    print(
        f"  loaded {before:,} rows -> {len(df):,} usable "
        f"({removed:,} empty/duplicate removed)"
    )
    return df


def remove_source_artifacts(text: str) -> str:
    """Drop the Reuters dateline and any leftover agency tag."""
    text = DATELINE.sub("", text)
    return AGENCY_MENTION.sub("", text).strip()


def dateline_share(df: pd.DataFrame) -> dict:
    """How much of each class carries the Reuters marker? Used by gaps.py."""
    has_marker = df["text"].str.contains(AGENCY_MENTION, na=False)
    out = {}
    for label in (config.LABEL_REAL, config.LABEL_FAKE):
        subset = has_marker[df["label"] == label]
        out[config.LABEL_NAMES[label]] = round(float(subset.mean()) * 100, 2)
    return out


def verify(df: pd.DataFrame) -> bool:
    """Compare the row counts against the figures quoted in the proposal."""
    real = int((df["label"] == config.LABEL_REAL).sum())
    fake = int((df["label"] == config.LABEL_FAKE).sum())
    print(f"  real articles : {real:,}")
    print(f"  fake articles : {fake:,}")
    print(f"  total         : {real + fake:,}")

    expected = config.EXPECTED_TOTAL
    if real + fake == expected:
        print(f"  matches the {expected:,} articles quoted in the proposal")
        return True

    # Duplicate removal legitimately shifts this a little.
    print(f"  note: proposal quotes {expected:,} raw rows before de-duplication")
    return False
