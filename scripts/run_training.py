#!/usr/bin/env python3
"""Train the proposed model and reproduce the reported results.

Writes a JSON report containing every number in Tables 4 through 7: the
per-epoch trajectory, per-grade precision/recall/F1 for both partitions,
aggregate metrics with bootstrap confidence intervals, and the significance
test on the generalization gap.

Usage
-----
    python scripts/run_training.py --aptos-dir DIR --messidor-root DIR

To train the rank-consistent variant instead of the published one:

    python scripts/run_training.py ... --head coral --fusion project
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import build_splits, make_loaders
from src.evaluate import collect_predictions, full_report, gap_test
from src.model import DRGrader
from src.preprocess import HistogramMatcher
from src.train import fit


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aptos-dir", required=True)
    p.add_argument("--messidor-root", required=True)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--tag", default="full")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--head", choices=["ornn", "coral"], default="ornn")
    p.add_argument("--fusion", choices=["truncate", "project"], default="truncate")
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    splits = build_splits(args.aptos_dir, args.messidor_root)
    splits.summary().to_csv(out / "dataset_summary.csv", index=False)

    matcher = HistogramMatcher(splits.aptos_train["filepath"].iloc[0])
    train_loader, val_loader, test_loader = make_loaders(
        splits, matcher, batch_size=args.batch_size, num_workers=args.num_workers
    )

    model = DRGrader(variant="full", head=args.head, fusion=args.fusion)
    model, history, best_epoch = fit(
        model, train_loader, val_loader, device,
        epochs=args.epochs, lr=args.lr, out_dir=args.out_dir,
        tag=args.tag, seed=args.seed,
    )

    print("\nevaluating best checkpoint")
    y_val, p_val = collect_predictions(model, val_loader, device, dual=True)
    y_test, p_test = collect_predictions(model, test_loader, device, dual=True)

    report = {
        "config": vars(args),
        "best_epoch": best_epoch,
        "training_history": history,
        "aptos_validation": full_report(y_val, p_val, "APTOS validation"),
        "messidor_test": full_report(y_test, p_test, "Messidor-2 test"),
        "generalization_gap": gap_test(y_val, p_val, y_test, p_test),
    }

    path = out / f"{args.tag}_report.json"
    path.write_text(json.dumps(report, indent=2))

    a, m, g = report["aptos_validation"], report["messidor_test"], report["generalization_gap"]
    print(f"\nAPTOS validation  QWK {a['qwk']:.3f} {a['qwk_ci']}  "
          f"acc {a['accuracy']:.3f}  within-1 {a['within_one_grade']:.3f}")
    print(f"Messidor-2 test   QWK {m['qwk']:.3f} {m['qwk_ci']}  "
          f"acc {m['accuracy']:.3f}  within-1 {m['within_one_grade']:.3f}")
    print(f"gap {g['observed_gap']:.3f} {g['ci']}  P(gap<=0) = {g['p_gap_le_zero']}")
    print(f"\nfull report: {path}")


if __name__ == "__main__":
    main()
