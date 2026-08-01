"""Image preprocessing for the two branches.

Branch A (EfficientNet-B0) gets Ben Graham normalisation, which flattens the
illumination gradient and makes vessels stand out. Branch B (EfficientNet-B3)
gets CLAHE, which pushes local contrast up so microaneurysms survive.

Messidor-2 images are additionally histogram-matched to a fixed APTOS
reference before either branch sees them. APTOS images are not matched.
"""

import cv2
import numpy as np
from skimage.exposure import match_histograms


def circle_crop(img):
    """Crop to the retinal disc and drop the black border around it."""
    h, w = img.shape[:2]
    r = min(h, w) // 2
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w // 2, h // 2), r, 255, -1)
    out = cv2.bitwise_and(img, img, mask=mask)
    cy, cx = h // 2, w // 2
    return out[max(0, cy - r):cy + r, max(0, cx - r):cx + r]


def ben_graham(img, sigma=10):
    """Subtract a local Gaussian estimate of the background illumination.

    Introduced by Ben Graham for the 2015 Kaggle DR competition and still the
    default first move on fundus photographs.
    """
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 4, blurred, -4, 128)


def clahe(img, clip_limit=2.0, tile_grid=(8, 8)):
    """Contrast-limited adaptive histogram equalisation on the L channel."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    lab = cv2.merge((op.apply(l), a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


class HistogramMatcher:
    """Matches an image's intensity distribution to a fixed reference.

    The reference is one APTOS training image, chosen arbitrarily (the first
    row of the shuffled training split). It is loaded once and reused, so the
    transform is identical for training and test images and no test-set
    statistics leak into it.
    """

    def __init__(self, reference_path):
        bgr = cv2.imread(str(reference_path))
        if bgr is None:
            raise FileNotFoundError(f"reference image not readable: {reference_path}")
        self.reference = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __call__(self, img):
        return match_histograms(img, self.reference, channel_axis=-1).astype(np.uint8)


def branch_a_view(img):
    """Ben Graham view, fed to the 224x224 branch."""
    return ben_graham(circle_crop(img))


def branch_b_view(img):
    """CLAHE view, fed to the 300x300 branch."""
    return clahe(circle_crop(img))
