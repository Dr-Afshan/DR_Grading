"""Training loop.

Checkpoint selection watches QWK on the APTOS validation split and keeps the
best epoch. The Messidor test split is never consulted during training, which
is the whole basis for reporting it as held-out.

The original run went ten epochs and peaked at epoch 8; validation QWK had
already flattened by epoch 4 and fell back over the last two. Ten is kept as
the default for reproducibility, not because it is optimal.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score
from torch.amp import GradScaler, autocast

from .model import OrdinalLoss


def build_criterion(model):
    return OrdinalLoss(model.num_classes) if model.is_ordinal else nn.CrossEntropyLoss()


def run_epoch(model, loader, optimizer, criterion, device, dual, scaler, log_every=20):
    model.train()
    losses, preds, trues = [], [], []
    use_amp = device.type == "cuda"

    for i, batch in enumerate(loader):
        xa, xb, y = batch[0], batch[1], batch[2]
        xa, y = xa.to(device), y.to(device)
        xb = xb.to(device) if dual else None

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp):
            logits = model(xa, xb) if dual else model(xa)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        losses.append(loss.item())
        preds.extend(model.predict(logits).detach().cpu().tolist())
        trues.extend(y.detach().cpu().tolist())

        if log_every and i % log_every == 0:
            print(f"    batch {i}/{len(loader)}  loss={loss.item():.4f}", flush=True)

    qwk = cohen_kappa_score(trues, preds, weights="quadratic", labels=[0, 1, 2, 3, 4])
    return float(np.mean(losses)), float(qwk)


@torch.no_grad()
def validate(model, loader, device, dual):
    model.eval()
    preds, trues = [], []
    use_amp = device.type == "cuda"
    for batch in loader:
        xa, xb, y = batch[0], batch[1], batch[2]
        xa = xa.to(device)
        xb = xb.to(device) if dual else None
        with autocast(device_type=device.type, enabled=use_amp):
            logits = model(xa, xb) if dual else model(xa)
        preds.extend(model.predict(logits).cpu().tolist())
        trues.extend(y.tolist())
    return float(cohen_kappa_score(trues, preds, weights="quadratic", labels=[0, 1, 2, 3, 4]))


def fit(model, train_loader, val_loader, device, epochs=10, lr=1e-4,
        out_dir="results", tag="full", seed=42):
    """Train and keep the best-validation checkpoint.

    Seeding torch here is a deliberate change from the original notebook,
    which seeded only the dataset splits. Without it the reported figures
    cannot be reproduced exactly even from identical code.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / f"{tag}_best.pt"
    resume_path = out / f"{tag}_resume.pt"

    model = model.to(device)
    criterion = build_criterion(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = GradScaler(device=device.type, enabled=(device.type == "cuda"))
    dual = model.dual

    history, best_qwk, best_epoch = [], -1.0, -1
    start_epoch = 1

    # Pick up where a previous run stopped. weights_only=False is required
    # because the payload holds the history list, not just tensors.
    if resume_path.exists():
        try:
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scaler.load_state_dict(ckpt["scaler"])
            history = ckpt["history"]
            best_qwk = ckpt["best_qwk"]
            best_epoch = ckpt["best_epoch"]
            start_epoch = ckpt["epoch"] + 1
            if start_epoch > epochs:
                print(f"[{tag}] already finished {ckpt['epoch']} epochs, nothing to do")
            else:
                print(f"[{tag}] resuming at epoch {start_epoch} "
                      f"(best so far {best_qwk:.4f} at epoch {best_epoch})")
        except Exception as e:
            print(f"[{tag}] resume checkpoint unreadable ({e}); starting fresh")
            start_epoch, history, best_qwk, best_epoch = 1, [], -1.0, -1

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        print(f"\nepoch {epoch}/{epochs}  [{tag}]", flush=True)
        loss, train_qwk = run_epoch(model, train_loader, optimizer, criterion,
                                    device, dual, scaler)
        val_qwk = validate(model, val_loader, device, dual)
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch, "loss": round(loss, 4),
            "train_qwk": round(train_qwk, 4),
            "val_qwk": round(val_qwk, 4),
            "seconds": round(elapsed, 1),
        })
        print(f"  loss={loss:.4f}  train_qwk={train_qwk:.4f}  "
              f"val_qwk={val_qwk:.4f}  ({elapsed/60:.1f} min)", flush=True)

        if val_qwk > best_qwk:
            best_qwk, best_epoch = val_qwk, epoch
            torch.save(model.state_dict(), best_path)
            print(f"  new best, checkpoint saved", flush=True)

        # Written every epoch, not just on improvement, so a run that dies
        # mid-training loses one epoch rather than all of them.
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "best_qwk": best_qwk,
            "best_epoch": best_epoch,
        }, resume_path)

    (out / f"{tag}_history.json").write_text(json.dumps({
        "tag": tag, "best_epoch": best_epoch,
        "best_val_qwk": round(best_qwk, 4), "history": history,
    }, indent=2))

    print(f"\nbest val QWK {best_qwk:.4f} at epoch {best_epoch}")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    return model, history, best_epoch
