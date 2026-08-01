"""Regression tests.

The confusion matrices below are the ones printed in Figure 4 of the paper.
Everything in Tables 5, 6 and 7 is derived from them, so if these tests pass
the reported metrics can be recomputed from scratch by anyone.

    python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import full_report, gap_test, within_one
from src.model import DRGrader, OrdinalHead, ordinal_targets

APTOS_CM = np.array([
    [348, 13, 0, 0, 0],
    [12, 45, 15, 1, 1],
    [2, 24, 151, 16, 7],
    [0, 3, 14, 15, 7],
    [0, 7, 12, 8, 32],
])
MESSIDOR_CM = np.array([
    [228, 71, 7, 0, 0],
    [47, 28, 6, 0, 0],
    [19, 31, 51, 2, 1],
    [0, 1, 11, 11, 0],
    [1, 0, 4, 2, 3],
])


def expand(cm):
    true, pred = [], []
    for i in range(5):
        for j in range(5):
            true += [i] * cm[i, j]
            pred += [j] * cm[i, j]
    return np.array(true), np.array(pred)


@pytest.fixture(scope="module")
def aptos():
    return expand(APTOS_CM)


@pytest.fixture(scope="module")
def messidor():
    return expand(MESSIDOR_CM)


def test_partition_sizes(aptos, messidor):
    assert len(aptos[0]) == 733
    assert len(messidor[0]) == 524


def test_headline_kappas(aptos, messidor):
    assert full_report(*aptos, n_boot=200)["qwk"] == pytest.approx(0.8815, abs=1e-3)
    assert full_report(*messidor, n_boot=200)["qwk"] == pytest.approx(0.6790, abs=1e-3)


def test_accuracy(aptos, messidor):
    assert full_report(*aptos, n_boot=200)["accuracy"] == pytest.approx(0.806, abs=1e-3)
    assert full_report(*messidor, n_boot=200)["accuracy"] == pytest.approx(0.613, abs=1e-3)


def test_within_one_grade_barely_moves(aptos, messidor):
    """The paper's central claim: ordering survives the domain shift."""
    a = within_one(*aptos)
    m = within_one(*messidor)
    assert a == pytest.approx(0.955, abs=2e-3)
    assert m == pytest.approx(0.937, abs=2e-3)
    assert a - m < 0.03


def test_referable_operating_point(aptos, messidor):
    a = full_report(*aptos, n_boot=200)
    m = full_report(*messidor, n_boot=200)
    assert a["referable_sensitivity"] == pytest.approx(0.879, abs=2e-3)
    assert m["referable_sensitivity"] == pytest.approx(0.620, abs=2e-3)
    assert a["referable_specificity"] > 0.96
    assert m["referable_specificity"] > 0.96


def test_generalization_gap_is_significant(aptos, messidor):
    g = gap_test(*aptos, *messidor, n_boot=1000)
    assert g["observed_gap"] == pytest.approx(0.202, abs=2e-3)
    assert g["ci"][0] > 0
    assert g["p_gap_le_zero"] < 0.01


def test_ordinal_target_encoding():
    t = ordinal_targets(torch.tensor([0, 1, 2, 3, 4]))
    assert t.int().tolist() == [
        [0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]
    ]


def test_coral_head_is_rank_monotonic_and_ornn_is_not():
    """The distinction the manuscript now makes explicit in Section 3.6."""
    torch.manual_seed(0)
    h = torch.randn(500, 128)

    coral = torch.sigmoid(OrdinalHead(128, kind="coral")(h))
    assert not (coral[:, :-1] < coral[:, 1:]).any(), "CORAL must never invert"

    ornn = torch.sigmoid(OrdinalHead(128, kind="ornn")(h))
    assert (ornn[:, :-1] < ornn[:, 1:]).any(), "OR-CNN is free to invert"


@pytest.mark.parametrize("variant", ["b0_ce", "b0_ordinal", "dual_concat", "full"])
def test_every_ablation_variant_runs(variant):
    model = DRGrader(variant=variant, pretrained=False)
    xa, xb = torch.randn(2, 3, 224, 224), torch.randn(2, 3, 300, 300)
    logits = model(xa, xb) if model.dual else model(xa)
    expected = 5 if variant == "b0_ce" else 4
    assert logits.shape == (2, expected)
    assert model.predict(logits).shape == (2,)
