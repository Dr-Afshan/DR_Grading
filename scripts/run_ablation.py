#!/usr/bin/env python3
"""Run the component ablation and write the paper's ablation table.

Four variants plus the full model, each trained under identical settings and
evaluated on both partitions. Each row answers one question:

    b0_ce           what does a plain single-backbone classifier get?
    b0_ordinal      does the ordinal formulation help on its own?
    dual_concat     does the attention gate beat plain concatenation?
    dual_same_pre   is preprocessing diversity doing anything that resolution
                    diversity is not already doing?
    full            the proposed model

The fourth row is the one that matters most. Without it there is no evidence
that pairing different preprocessing with different resolutions beats simply
running the same image at two scales, which is the paper's actual novelty
claim.

Budget roughly 4 hours per dual-branch variant and 2 for the single-backbone
ones on the hardware the original run used.

Usage
-----
    python scripts/run_ablation.py --aptos-dir DIR --messidor-root DIR
    python scripts/run_ablation.py ... --variants full dual_concat
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import build_splits, make_loaders
from src.evaluate import collect_predictions, full_report
from src.model import DRGrader
from src.preprocess import HistogramMatcher
from src.train import fit

# (tag, variant, same_preprocessing, description for the table)
ABLATION_ROWS = [
    ("b0_ce", "b0_ce", False, "EfficientNet-B0 + cross-entropy"),
    ("b0_ordinal", "b0_ordinal", False, "EfficientNet-B0 + ordinal head"),
    ("dual_concat", "dual_concat", False, "Dual-branch + concat (no gate)"),
    ("dual_same_pre", "full", True, "Dual-branch, same preprocessing, + gate"),
    ("full", "full", False, "Full model (dual + gate + ordinal)"),
]

ISOLATES = {
    "b0_ce": "Baseline",
    "b0_ordinal": "Value of the ordinal formulation",
    "dual_concat": "Value of the attention gate",
    "dual_same_pre": "Value of preprocessing diversity",
    "full": "Proposed",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aptos-dir", required=True)
    p.add_argument("--messidor-root", required=True)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head", choices=["ornn", "coral"], default="ornn",
                   help="ornn reproduces the published run; coral adds the "
                        "rank-monotonicity guarantee")
    p.add_argument("--fusion", choices=["truncate", "project"], default="truncate",
                   help="truncate reproduces the published run")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--variants", nargs="*", default=None,
                   help="subset of tags to run; default is all five")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    splits = build_splits(args.aptos_dir, args.messidor_root)
    splits.summary().to_csv(out / "dataset_summary.csv", index=False)

    matcher = HistogramMatcher(splits.aptos_train["filepath"].iloc[0])

    rows = [r for r in ABLATION_ROWS
            if args.variants is None or r[0] in args.variants]
    if not rows:
        raise SystemExit(f"no matching variants; choose from "
                         f"{[r[0] for r in ABLATION_ROWS]}")

    results = {}
    for tag, variant, same_pre, description in rows:
        print("\n" + "=" * 68)
        print(f"{tag}  --  {description}")
        print("=" * 68)

        train_loader, val_loader, test_loader = make_loaders(
            splits, matcher,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            same_preprocessing=same_pre,
        )

        model = DRGrader(variant=variant, head=args.head, fusion=args.fusion)
        model, history, best_epoch = fit(
            model, train_loader, val_loader, device,
            epochs=args.epochs, lr=args.lr, out_dir=args.out_dir, tag=tag,
        )

        yv, pv = collect_predictions(model, val_loader, device, dual=model.dual)
        yt, pt = collect_predictions(model, test_loader, device, dual=model.dual)

        results[tag] = {
            "description": description,
            "isolates": ISOLATES[tag],
            "best_epoch": best_epoch,
            "history": history,
            "aptos": full_report(yv, pv, "APTOS validation"),
            "messidor": full_report(yt, pt, "Messidor-2 test"),
        }

        (out / "ablation.json").write_text(json.dumps(results, indent=2))
        print(f"  APTOS QWK    {results[tag]['aptos']['qwk']:.4f}")
        print(f"  Messidor QWK {results[tag]['messidor']['qwk']:.4f}")

    table = pd.DataFrame([{
        "Variant": r["description"],
        "Isolates": r["isolates"],
        "APTOS QWK": f"{r['aptos']['qwk']:.3f}",
        "Messidor-2 QWK": f"{r['messidor']['qwk']:.3f}",
    } for r in results.values()])

    table.to_csv(out / "table8_ablation.csv", index=False)
    (out / "table8_ablation.md").write_text(table.to_markdown(index=False))

    print("\n" + "=" * 68)
    print(table.to_string(index=False))
    print("=" * 68)
    print(f"\nwritten to {out/'table8_ablation.csv'} and {out/'table8_ablation.md'}")
    print("paste these into Table 8 of the manuscript")


if __name__ == "__main__":
    main()
