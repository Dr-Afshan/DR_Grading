#!/usr/bin/env python3
"""Print the grade distribution of every partition.

This is what fills the Messidor-2 training row of Table 2, which is the one
number in the manuscript that cannot be recovered from the confusion matrices.
Runs in seconds; needs the CSVs but not the images.

Usage
-----
    python scripts/dataset_stats.py --aptos-dir DIR --messidor-root DIR
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import build_splits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aptos-dir", required=True)
    p.add_argument("--messidor-root", required=True)
    p.add_argument("--out", default="results/dataset_summary.csv")
    args = p.parse_args()

    splits = build_splits(args.aptos_dir, args.messidor_root)
    summary = splits.summary()

    print()
    print(summary.to_string(index=False))
    print()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    print(f"written to {out}")
    print("\nThe 'Messidor train' row is the one Table 2 is missing.")


if __name__ == "__main__":
    main()
