"""Model definitions.

The proposed network runs EfficientNet-B0 and B3 in parallel over two
differently preprocessed views, fuses them with a learned per-channel gate,
and predicts grade through an ordinal head.

Everything needed for the component ablation lives here too, behind the
``variant`` argument, so all five rows of the ablation table come from one
class under one training script.

Two implementation details are worth reading before you trust the numbers.

Fusion width. B0 emits 1280 features and B3 emits 1536. The original run made
these compatible by slicing B3 down to its first 1280 channels, which throws
away 16.7% of that branch and assumes channel i of one backbone corresponds to
channel i of the other. That is preserved here as ``fusion="truncate"`` so the
published results can be reproduced exactly, but ``fusion="project"`` is the
defensible alternative and is what new work should use.

Ordinal head. ``head="ornn"`` gives each of the K-1 thresholds its own weight
vector, which is the OR-CNN formulation of Niu et al. (2016) and is what
produced the reported results. It does not guarantee rank monotonicity. The
``head="coral"`` option imposes the shared-weight constraint of Cao et al.
(2020), which does. Switching heads is the cheapest available upgrade to the
model's theoretical footing.
"""

import timm
import torch
import torch.nn as nn

VARIANTS = ("b0_ce", "b0_ordinal", "dual_concat", "full")


class OrdinalHead(nn.Module):
    """K-1 binary threshold logits.

    ornn  : independent weight vector per threshold (Niu et al., 2016)
    coral : one shared weight vector, K-1 free biases (Cao et al., 2020)
    """

    def __init__(self, in_features, num_classes=5, kind="ornn"):
        super().__init__()
        if kind not in ("ornn", "coral"):
            raise ValueError(f"unknown head kind: {kind}")
        self.kind = kind
        self.num_classes = num_classes
        if kind == "ornn":
            self.fc = nn.Linear(in_features, num_classes - 1)
        else:
            self.fc = nn.Linear(in_features, 1, bias=False)
            self.biases = nn.Parameter(torch.zeros(num_classes - 1))

    def forward(self, x):
        if self.kind == "ornn":
            return self.fc(x)
        return self.fc(x) + self.biases


def ordinal_targets(y, num_classes=5):
    """y -> binary matrix where column k is 1 when the grade exceeds k."""
    ks = torch.arange(num_classes - 1, device=y.device).unsqueeze(0)
    return (y.unsqueeze(1) > ks).float()


class OrdinalLoss(nn.Module):
    """Unweighted mean BCE across the K-1 threshold subtasks."""

    def __init__(self, num_classes=5):
        super().__init__()
        self.num_classes = num_classes
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, y):
        return self.bce(logits, ordinal_targets(y, self.num_classes))


def ordinal_to_label(logits):
    """Count the thresholds the model says we are past."""
    return (torch.sigmoid(logits) > 0.5).sum(dim=1)


class DRGrader(nn.Module):
    """One class covering the proposed model and every ablation variant.

    variant:
        b0_ce        single B0 backbone, 5-way softmax (the baseline)
        b0_ordinal   single B0 backbone, ordinal head
        dual_concat  both backbones, plain concatenation, no gate
        full         both backbones, attention gate (proposed)
    """

    def __init__(self, variant="full", num_classes=5, head="ornn",
                 fusion="truncate", pretrained=True, dropout=0.3):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")

        self.variant = variant
        self.num_classes = num_classes
        self.fusion = fusion
        self.dual = variant in ("dual_concat", "full")

        self.b0 = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        f0 = self.b0.num_features

        if self.dual:
            self.b3 = timm.create_model("efficientnet_b3", pretrained=pretrained, num_classes=0)
            f3 = self.b3.num_features
        else:
            self.b3 = None
            f3 = 0

        if variant == "full":
            self.att = nn.Sequential(
                nn.Linear(f0 + f3, 256),
                nn.ReLU(),
                nn.Linear(256, f0),
                nn.Sigmoid(),
            )
            if fusion == "project":
                self.proj_a = nn.Sequential(nn.Linear(f0, f0), nn.ReLU())
                self.proj_b = nn.Sequential(nn.Linear(f3, f0), nn.ReLU())
            elif fusion != "truncate":
                raise ValueError("fusion must be 'truncate' or 'project'")
            fused_dim = f0
        elif variant == "dual_concat":
            fused_dim = f0 + f3
        else:
            fused_dim = f0

        out_dim = num_classes if variant == "b0_ce" else num_classes - 1
        self.bottleneck = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        if variant == "b0_ce":
            self.head = nn.Linear(128, out_dim)
        else:
            self.head = OrdinalHead(128, num_classes, kind=head)

    def features(self, xa, xb=None):
        fa = self.b0(xa)
        if not self.dual:
            return fa

        fb = self.b3(xb)
        if self.variant == "dual_concat":
            return torch.cat([fa, fb], dim=1)

        gate = self.att(torch.cat([fa, fb], dim=1))
        if self.fusion == "project":
            fa, fb = self.proj_a(fa), self.proj_b(fb)
        else:
            fb = fb[:, : fa.shape[1]]
        return fa * gate + fb * (1 - gate)

    def forward(self, xa, xb=None):
        return self.head(self.bottleneck(self.features(xa, xb)))

    @property
    def is_ordinal(self):
        return self.variant != "b0_ce"

    def predict(self, logits):
        if self.is_ordinal:
            return ordinal_to_label(logits)
        return logits.argmax(dim=1)
