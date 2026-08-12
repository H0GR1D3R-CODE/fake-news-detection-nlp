"""
One-time setup: fetch the dataset and check it against the proposal.

    python setup_data.py            download if missing
    python setup_data.py --force    re-download even if the files exist

The files are the Kaggle "Fake and Real News Dataset" (ISOT). They are pulled
from a public mirror so that no Kaggle account or API token is needed - the
CSVs are byte-for-byte the same two files.
"""

import argparse
import sys

from src import config
from src.data_loader import dateline_share, ensure_dataset, load_dataset, verify


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify the dataset")
    parser.add_argument("--force", action="store_true", help="re-download the CSVs")
    args = parser.parse_args()

    print("=" * 70)
    print(" FAKE NEWS DETECTION - DATASET SETUP")
    print("=" * 70)
    print(f" source : {config.KAGGLE_PAGE}")
    print(f" target : {config.DATA_DIR}")
    print()

    print("[1/3] Fetching files")
    try:
        ensure_dataset(force=args.force)
    except Exception as exc:
        print(f"\n  download failed: {exc}")
        print("  Download True.csv and Fake.csv manually from:")
        print(f"    {config.KAGGLE_PAGE}")
        print(f"  and place them in {config.DATA_DIR}")
        return 1

    print("\n[2/3] Reading and cleaning")
    df = load_dataset()

    print("\n[3/3] Verifying against the proposal")
    verify(df)

    print("\n  columns   :", ", ".join(df.columns[:5]))
    print("  subjects  :", ", ".join(sorted(df["subject"].dropna().unique())[:8]))

    share = dateline_share(df)
    print("\n  Reuters marker present in:")
    for name, pct in share.items():
        print(f"    {name:<5} {pct:5.1f}% of articles")
    if share.get("REAL", 0) - share.get("FAKE", 0) > 50:
        print("  -> strong source artefact; handled in the Gap 2 experiment.")

    print("\nDone. Next:  python train.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
