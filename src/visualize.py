"""Figures.

Every plot the paper needs, plus the diagnostics that were in the original
notebook. All of them write a 300 dpi PNG so the output is submission-ready
rather than screenshot-ready.

One gap this closes: the Figure 4 caption in the submitted manuscript promises
"training loss / QWK curves (bottom)" and the figure only contains confusion
matrices. `training_curves` produces the missing panel.
"""

import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

# Headless only outside a notebook. Forcing Agg unconditionally would stop
# figures displaying inline on Kaggle.
IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from .model import ordinal_to_label
from .preprocess import branch_a_view, branch_b_view, circle_crop

GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
DPI = 300


def _save(fig, out_path):
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
        print(f"  saved {out_path}")
    if IN_NOTEBOOK:
        plt.show()
    else:
        plt.close(fig)
    return fig


def _load_rgb(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _denorm(tensor):
    """Undo the Normalize() so a transformed tensor can be shown."""
    arr = tensor.permute(1, 2, 0).cpu().numpy()
    return (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)


# --------------------------------------------------------------------------
# Figure 1 — one example per severity grade
# --------------------------------------------------------------------------
def grade_samples(df, out_path=None, seed=42):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
    for grade in range(5):
        subset = df[df["diagnosis"] == grade]
        ax = axes[grade]
        if len(subset) == 0:
            ax.text(0.5, 0.5, "none", ha="center", va="center")
            ax.axis("off")
            continue
        path = subset["filepath"].iloc[int(rng.integers(0, len(subset)))]
        ax.imshow(_load_rgb(path))
        ax.set_title(f"Grade {grade}: {GRADE_NAMES[grade]}", fontsize=13)
        ax.axis("off")
    fig.suptitle("Fundus appearance across DR severity grades", fontsize=16, y=1.02)
    fig.tight_layout()
    return _save(fig, out_path)


# --------------------------------------------------------------------------
# Figure 2 — the preprocessing pipeline, stage by stage
# --------------------------------------------------------------------------
def preprocessing_stages(path, matcher=None, apply_match=False, tf_a=None, tf_b=None,
                         title="", out_path=None):
    img = _load_rgb(path)
    matched = matcher(img) if (apply_match and matcher is not None) else img.copy()

    stages = [img, matched, circle_crop(matched),
              branch_a_view(matched), branch_b_view(matched)]
    titles = ["Original", "Histogram matched", "Circle crop",
              "Ben Graham (branch A)", "CLAHE (branch B)"]

    if tf_a is not None and tf_b is not None:
        stages.append(_denorm(tf_a(image=branch_a_view(matched))["image"]))
        stages.append(_denorm(tf_b(image=branch_b_view(matched))["image"]))
        titles += ["Branch A tensor (224)", "Branch B tensor (300)"]

    n = len(stages)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 4))
    for ax, im, t in zip(np.ravel(axes), stages, titles):
        ax.imshow(im)
        ax.set_title(t, fontsize=11)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=15, y=1.04)
    fig.tight_layout()
    return _save(fig, out_path)


def domain_comparison(aptos_path, messidor_path, matcher, tf_a=None, tf_b=None,
                      out_path=None):
    """APTOS on top, Messidor below, so the domain gap is visible directly."""
    rows = [(_load_rgb(aptos_path), False, "APTOS"),
            (_load_rgb(messidor_path), True, "Messidor-2")]
    titles = ["Original", "Histogram matched", "Circle crop",
              "Ben Graham (A)", "CLAHE (B)"]
    ncol = len(titles) + (2 if tf_a is not None else 0)

    fig, axes = plt.subplots(2, ncol, figsize=(3.1 * ncol, 8))
    for r, (img, match, label) in enumerate(rows):
        matched = matcher(img) if match else img.copy()
        stages = [img, matched, circle_crop(matched),
                  branch_a_view(matched), branch_b_view(matched)]
        names = list(titles)
        if tf_a is not None and tf_b is not None:
            stages.append(_denorm(tf_a(image=branch_a_view(matched))["image"]))
            stages.append(_denorm(tf_b(image=branch_b_view(matched))["image"]))
            names += ["Branch A tensor", "Branch B tensor"]
        for c, (im, t) in enumerate(zip(stages, names)):
            axes[r, c].imshow(im)
            axes[r, c].set_title(f"{label}: {t}", fontsize=10)
            axes[r, c].axis("off")
    fig.suptitle("Preprocessing applied to both domains", fontsize=16, y=1.01)
    fig.tight_layout()
    return _save(fig, out_path)


# --------------------------------------------------------------------------
# Figure 4 (top) — training trajectory
# --------------------------------------------------------------------------
def training_curves(history, out_path=None, smooth_weight=0.6):
    ep = [h["epoch"] for h in history]
    loss = np.array([h["loss"] for h in history])
    tq = np.array([h["train_qwk"] for h in history])
    vq = np.array([h["val_qwk"] for h in history])

    def smooth(series, w):
        out, last = [], series[0]
        for v in series:
            last = last * w + (1 - w) * v
            out.append(last)
        return np.array(out)

    best = int(np.argmax(vq)) + 1
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    axes[0].plot(ep, loss, "o-", color="#c0392b", alpha=0.35, label="raw")
    axes[0].plot(ep, smooth(loss, smooth_weight), color="#c0392b", lw=2, label="smoothed")
    axes[0].set(xlabel="Epoch", ylabel="Ordinal loss", title="Training loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(ep, tq, "o-", color="#2980b9", label="Train")
    axes[1].plot(ep, vq, "s-", color="#27ae60", label="APTOS validation")
    axes[1].axvline(best, color="#f39c12", ls="--", label=f"Best (epoch {best})")
    axes[1].set(xlabel="Epoch", ylabel="Quadratic weighted kappa", title="QWK")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    ax = axes[2]
    ax.plot(ep, loss, color="#c0392b", label="Loss")
    ax.set(xlabel="Epoch", ylabel="Loss")
    tw = ax.twinx()
    tw.plot(ep, vq, color="#27ae60", label="Val QWK")
    tw.set_ylabel("Validation QWK")
    ax.set_title("Loss against validation QWK")
    ax.grid(alpha=0.3)

    gap = tq[-1] - vq[-1]
    fig.suptitle(f"Training trajectory (final train-validation QWK gap {gap:.3f})",
                 fontsize=14, y=1.04)
    fig.tight_layout()
    return _save(fig, out_path)


# --------------------------------------------------------------------------
# Figure 4 (bottom) — confusion matrices
# --------------------------------------------------------------------------
def confusion_matrices(y_true_a, y_pred_a, y_true_b, y_pred_b,
                       name_a="APTOS validation", name_b="Messidor-2 test",
                       out_path=None, normalise=False):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (yt, yp, name, cmap) in zip(axes, [
        (y_true_a, y_pred_a, name_a, "Blues"),
        (y_true_b, y_pred_b, name_b, "Greens"),
    ]):
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2, 3, 4])
        shown = cm.astype(float) / np.maximum(cm.sum(1, keepdims=True), 1) if normalise else cm
        sns.heatmap(shown, annot=True, fmt=".2f" if normalise else "d",
                    cmap=cmap, cbar=True, ax=ax,
                    xticklabels=range(5), yticklabels=range(5))
        within = float(np.mean(np.abs(np.asarray(yt) - np.asarray(yp)) <= 1))
        ax.set(xlabel="Predicted grade", ylabel="True grade")
        ax.set_title(f"{name}\nn={len(yt)}, within one grade {within:.1%}", fontsize=12)
    fig.tight_layout()
    return _save(fig, out_path)


def per_grade_bars(report_a, report_b, name_a="APTOS", name_b="Messidor-2",
                   out_path=None):
    """Where the domain shift actually lands, grade by grade."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    width = 0.38
    x = np.arange(5)
    for ax, metric in zip(axes, ["precision", "recall", "f1"]):
        a = [r[metric] for r in report_a["per_grade"]]
        b = [r[metric] for r in report_b["per_grade"]]
        ax.bar(x - width / 2, a, width, label=name_a, color="#2980b9")
        ax.bar(x + width / 2, b, width, label=name_b, color="#27ae60")
        ax.set(xlabel="Grade", ylabel=metric.capitalize(),
               title=metric.capitalize(), ylim=(0, 1))
        ax.set_xticks(x)
        ax.set_xticklabels([f"{i}\n{GRADE_NAMES[i][:4]}" for i in range(5)], fontsize=9)
        ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Per-grade performance, in domain against held out", fontsize=14, y=1.04)
    fig.tight_layout()
    return _save(fig, out_path)


# --------------------------------------------------------------------------
# Grad-CAM: what each branch is looking at
# --------------------------------------------------------------------------
def branch_gradcam(model, xa, xb, device, branch="a", threshold_index=None):
    """Gradient-weighted activation map for one backbone.

    Hooks the final conv layer of the chosen branch, backpropagates one
    threshold logit, and weights the activations by their mean gradient.
    """
    model.eval()
    xa_b = xa.unsqueeze(0).to(device)
    xb_b = xb.unsqueeze(0).to(device) if xb is not None else None

    backbone = model.b0 if branch == "a" else model.b3
    if backbone is None:
        raise ValueError("this variant has no branch B")
    target_layer = backbone.conv_head

    acts, grads = [], []
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    try:
        logits = model(xa_b, xb_b) if model.dual else model(xa_b)
        if threshold_index is None:
            threshold_index = logits.shape[1] - 1
        model.zero_grad()
        logits[0, threshold_index].backward(retain_graph=True)

        act, grad = acts[0][0], grads[0][0]
        weights = grad.mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * act).sum(dim=0))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cv2.resize(cam.detach().cpu().numpy(), (224, 224))
    finally:
        h1.remove()
        h2.remove()


def branch_dashboard(model, dataset, idx, device, out_path=None):
    """Six panels: what each branch attends to, how the gate weighed them,
    and what the model concluded.

    This is the only view that shows the attention gate doing its job, which
    is otherwise an untested assumption in the paper.
    """
    if not model.dual:
        raise ValueError("dashboard needs a dual-branch variant")

    xa, xb, y = dataset[idx][:3]
    base = cv2.resize(_load_rgb(dataset.paths[idx]), (224, 224))

    cam_a = branch_gradcam(model, xa, xb, device, "a")
    cam_b = branch_gradcam(model, xa, xb, device, "b")

    with torch.no_grad():
        xa_b, xb_b = xa.unsqueeze(0).to(device), xb.unsqueeze(0).to(device)
        fa, fb = model.b0(xa_b), model.b3(xb_b)
        gate = model.att(torch.cat([fa, fb], dim=1)) if hasattr(model, "att") else None
        w_a = gate.mean().item() if gate is not None else 0.5
        logits = model(xa_b, xb_b)
        pred = int(ordinal_to_label(logits)[0]) if model.is_ordinal else int(logits.argmax(1)[0])
    w_b = 1 - w_a

    diff = cam_b - cam_a
    diff = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    axes[0, 0].imshow(base); axes[0, 0].set_title(f"Original (true grade {int(y)})")
    axes[0, 1].imshow(base); axes[0, 1].imshow(cam_a, cmap="jet", alpha=0.5)
    axes[0, 1].set_title("Grad-CAM, branch A (Ben Graham)")
    axes[0, 2].imshow(base); axes[0, 2].imshow(cam_b, cmap="jet", alpha=0.5)
    axes[0, 2].set_title("Grad-CAM, branch B (CLAHE)")
    for ax in np.ravel(axes[0]):
        ax.axis("off")

    im = axes[1, 0].imshow(diff, cmap="bwr")
    axes[1, 0].set_title("Difference (B minus A)")
    axes[1, 0].axis("off")
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046)

    bars = axes[1, 1].bar(["Branch A", "Branch B"], [w_a, w_b],
                          color=["#2980b9", "#27ae60"])
    axes[1, 1].set(ylim=(0, 1), title="Mean attention gate weight")
    for bar, w in zip(bars, [w_a, w_b]):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, w + 0.02,
                        f"{w:.3f}", ha="center")

    ax = axes[1, 2]
    ax.axis("off")
    correct = "correct" if pred == int(y) else f"off by {abs(pred - int(y))}"
    for i, line in enumerate([
        f"True grade:  {int(y)} ({GRADE_NAMES[int(y)]})",
        f"Predicted:   {pred} ({GRADE_NAMES[pred]})",
        f"Outcome:     {correct}",
        "",
        f"Gate weight A: {w_a:.3f}",
        f"Gate weight B: {w_b:.3f}",
    ]):
        ax.text(0, 0.9 - i * 0.14, line, fontsize=11, family="monospace")
    ax.set_title("Decision summary")

    fig.tight_layout()
    return _save(fig, out_path)


# --------------------------------------------------------------------------
# Ablation
# --------------------------------------------------------------------------
def ablation_chart(completed, out_path=None):
    """completed maps tag -> (aptos_qwk, messidor_qwk)."""
    order = [
        ("b0_ce", "B0 + cross-entropy"),
        ("b0_ordinal", "B0 + ordinal"),
        ("dual_concat", "Dual + concat"),
        ("dual_same_pre", "Dual, same preproc."),
        ("full", "Full model"),
    ]
    rows = [(label, completed[tag]) for tag, label in order if tag in completed]
    if not rows:
        raise ValueError("nothing to plot yet")

    labels = [r[0] for r in rows]
    a = [r[1][0] for r in rows]
    m = [r[1][1] for r in rows]
    x = np.arange(len(rows))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 5))
    b1 = ax.bar(x - width / 2, a, width, label="APTOS validation", color="#2980b9")
    b2 = ax.bar(x + width / 2, m, width, label="Messidor-2 test", color="#27ae60")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                    f"{bar.get_height():.3f}", ha="center", fontsize=9)
    ax.set(ylabel="Quadratic weighted kappa", title="Component ablation",
           ylim=(0, 1.02))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return _save(fig, out_path)


def generalization_gap(report_a, report_b, out_path=None):
    """The paper's central contrast: what collapses and what survives."""
    metrics = [
        ("QWK", report_a["qwk"], report_b["qwk"]),
        ("Accuracy", report_a["accuracy"], report_b["accuracy"]),
        ("Linear kappa", report_a["linear_kappa"], report_b["linear_kappa"]),
        ("Within one grade", report_a["within_one_grade"], report_b["within_one_grade"]),
        ("Referable sens.", report_a["referable_sensitivity"], report_b["referable_sensitivity"]),
        ("Referable spec.", report_a["referable_specificity"], report_b["referable_specificity"]),
    ]
    labels = [m[0] for m in metrics]
    a = [m[1] for m in metrics]
    b = [m[2] for m in metrics]
    x = np.arange(len(metrics))
    width = 0.38

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5),
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    ax1.bar(x - width / 2, a, width, label="APTOS validation", color="#2980b9")
    ax1.bar(x + width / 2, b, width, label="Messidor-2 test", color="#27ae60")
    ax1.set(ylabel="Value", title="In domain against held out", ylim=(0, 1.05))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax1.legend(); ax1.grid(alpha=0.3, axis="y")

    deltas = [bb - aa for aa, bb in zip(a, b)]
    colors = ["#c0392b" if d < -0.05 else "#7f8c8d" for d in deltas]
    ax2.barh(labels, deltas, color=colors)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set(xlabel="Change under domain shift", title="What survives the shift")
    ax2.grid(alpha=0.3, axis="x")
    ax2.tick_params(labelsize=9)

    fig.tight_layout()
    return _save(fig, out_path)
