#!/usr/bin/env python3
"""Multi-seed ablation.

The single-seed ablation put the no-gate variant ahead of the full model on
held-out data, but the spread across variants (about 0.03 QWK) sits inside the
bootstrap confidence intervals, so it cannot be told apart from initialisation
noise on one run each. This trains every variant under several seeds and reports
mean +/- standard deviation, which is what licenses any claim about whether a
component helps.

Fair comparison requires that at a given seed the only thing differing between
variants is the component under test. That means seeding everything that injects
randomness: weight initialisation, the sampler draws, the augmentation, and
cuDNN. The original training code seeded only torch and numpy inside fit(), and
built the model before that call, so weight init was not actually covered. This
script fixes that by seeding immediately before each model is constructed.

Usage
-----
    python scripts/run_multiseed.py --aptos-dir DIR --messidor-root DIR \\
        --seeds 42 1 2 --variants b0_ce b0_ordinal dual_concat dual_same_pre full

Reuses existing single-seed results: if results/{tag}_seed{S}_report.json already
exists it is loaded rather than retrained, so seed 42 (already run) is free.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import build_splits, make_loaders
from src.evaluate import collect_predictions, full_report
from src.model import DRGrader
from src.preprocess import HistogramMatcher
from src.train import fit

VARIANT_SPEC = {
    "b0_ce":         ("b0_ce",       False, "EfficientNet-B0 + cross-entropy"),
    "b0_ordinal":    ("b0_ordinal",  False, "EfficientNet-B0 + ordinal head"),
    "dual_concat":   ("dual_concat", False, "Dual-branch + concat (no gate)"),
    "dual_same_pre": ("full",        True,  "Dual-branch, same preprocessing, + gate"),
    "full":          ("full",        False, "Full model (dual + gate + ordinal)"),
}


def seed_everything(seed):
    """Cover every source of randomness before the model is built."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic cuDNN trades a little speed for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aptos-dir", required=True)
    p.add_argument("--messidor-root", required=True)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    p.add_argument("--variants", nargs="+", default=list(VARIANT_SPEC),
                   choices=list(VARIANT_SPEC))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head", choices=["ornn", "coral"], default="ornn")
    p.add_argument("--fusion", choices=["truncate", "project"], default="truncate")
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    splits = build_splits(args.aptos_dir, args.messidor_root)
    matcher = HistogramMatcher(splits.aptos_train["filepath"].iloc[0])

    # runs[tag][seed] = {"aptos": qwk, "messidor": qwk}
    runs = {tag: {} for tag in args.variants}

    for seed in args.seeds:
        for tag in args.variants:
            variant, same_pre, desc = VARIANT_SPEC[tag]
            report_path = out / f"{tag}_seed{seed}_report.json"

            if report_path.exists():
                saved = json.loads(report_path.read_text())
                runs[tag][seed] = {
                    "aptos": saved["aptos"]["qwk"],
                    "messidor": saved["messidor"]["qwk"],
                }
                print(f"[{tag} seed {seed}] loaded existing "
                      f"({runs[tag][seed]['aptos']:.3f} / {runs[tag][seed]['messidor']:.3f})")
                continue

            print("\n" + "=" * 70)
            print(f"{tag}  |  seed {seed}  |  {desc}")
            print("=" * 70, flush=True)

            seed_everything(seed)  # BEFORE the model is built, so init is seeded too

            train_loader, val_loader, test_loader = make_loaders(
                splits, matcher, batch_size=args.batch_size,
                num_workers=args.num_workers, same_preprocessing=same_pre,
            )
            model = DRGrader(variant=variant, head=args.head, fusion=args.fusion)
            model, history, best_epoch = fit(
                model, train_loader, val_loader, device,
                epochs=args.epochs, lr=args.lr, out_dir=args.out_dir,
                tag=f"{tag}_seed{seed}", seed=seed,
            )

            y_val, p_val = collect_predictions(model, val_loader, device, dual=model.dual)
            y_test, p_test = collect_predictions(model, test_loader, device, dual=model.dual)
            rep = {
                "tag": tag, "seed": seed, "best_epoch": best_epoch,
                "aptos": full_report(y_val, p_val, "APTOS validation"),
                "messidor": full_report(y_test, p_test, "Messidor-2 test"),
            }
            report_path.write_text(json.dumps(rep, indent=2))
            runs[tag][seed] = {"aptos": rep["aptos"]["qwk"], "messidor": rep["messidor"]["qwk"]}

            # clean up the per-seed resume file once the run is done
            for suffix in ("_resume.pt",):
                f = out / f"{tag}_seed{seed}{suffix}"
                if f.exists():
                    f.unlink()

            del model, train_loader, val_loader, test_loader
            torch.cuda.empty_cache()

            (out / "multiseed_progress.json").write_text(json.dumps(runs, indent=2))

    # ---- aggregate ----
    rows = []
    for tag in args.variants:
        seeds_done = sorted(runs[tag])
        a = np.array([runs[tag][s]["aptos"] for s in seeds_done])
        m = np.array([runs[tag][s]["messidor"] for s in seeds_done])
        rows.append({
            "Variant": VARIANT_SPEC[tag][2],
            "n_seeds": len(seeds_done),
            "APTOS (mean+/-sd)": f"{a.mean():.3f} +/- {a.std(ddof=1) if len(a) > 1 else 0:.3f}",
            "Messidor-2 (mean+/-sd)": f"{m.mean():.3f} +/- {m.std(ddof=1) if len(m) > 1 else 0:.3f}",
            "_messidor_mean": m.mean(),
            "_messidor_sd": m.std(ddof=1) if len(m) > 1 else 0.0,
        })

    table = pd.DataFrame(rows)
    display = table.drop(columns=["_messidor_mean", "_messidor_sd"])
    display.to_csv(out / "table8_multiseed.csv", index=False)
    (out / "table8_multiseed.md").write_text(display.to_markdown(index=False))

    print("\n" + "=" * 70)
    print(display.to_string(index=False))
    print("=" * 70)

    # ---- verdict on the two contested components ----
    def mean_sd(tag):
        r = next(x for x in rows if x["Variant"] == VARIANT_SPEC[tag][2])
        return r["_messidor_mean"], r["_messidor_sd"]

    print("\nHeld-out (Messidor-2) verdict:")
    if all(t in runs and runs[t] for t in ("dual_concat", "dual_same_pre", "full")):
        cm, cs = mean_sd("dual_concat")
        sm, ss = mean_sd("dual_same_pre")
        fm, fs = mean_sd("full")

        gate_delta = fm - sm            # full minus same-preprocessing = diverse-preproc effect
        # (gate effect needs a no-gate-diverse-preproc variant; dual_concat is the closest proxy)
        print(f"  dual_concat (no gate)       {cm:.3f} +/- {cs:.3f}")
        print(f"  dual_same_pre (gate, same)  {sm:.3f} +/- {ss:.3f}")
        print(f"  full (gate + diverse)       {fm:.3f} +/- {fs:.3f}")
        print()

        def overlaps(m1, s1, m2, s2):
            return abs(m1 - m2) < (s1 + s2)

        if fm > cm and not overlaps(fm, fs, cm, cs):
            print("  Full model beats no-gate beyond noise: the design is supported.")
        elif overlaps(fm, fs, cm, cs):
            print("  Full model and no-gate overlap within one SD: no evidence the")
            print("  gate/diversity help on held-out data. Report as such; do not")
            print("  claim them as positive contributions.")
        else:
            print("  No-gate beats full beyond noise: the added complexity hurts")
            print("  generalization. This is a finding, not a failure — it is your")
            print("  overfitting thesis demonstrated inside the ablation.")
    else:
        print("  (run dual_concat, dual_same_pre and full to get the verdict)")

    print(f"\nwritten to {out/'table8_multiseed.csv'}")


if __name__ == "__main__":
    main()
