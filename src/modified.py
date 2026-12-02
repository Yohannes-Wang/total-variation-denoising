"""The one change: choose lambda from the noisy image.

The iteration is still chambolle() from src/baseline.py.
The only difference is

    lambda = alpha * sigma_hat^2

where sigma_hat is estimated from horizontal neighbour differences.
alpha is chosen on validation images. The clean image is not an input.
"""

import numpy as np

from src.baseline import chambolle

# Converts a Gaussian median-absolute-deviation into a standard deviation.
# This is the constant given in the course guide.
_MAD_TO_SIGMA = 0.67449


def estimate_sigma(f):
    """Noise standard deviation from neighbour differences.

    On a flat region, f[j+1] - f[j] has variance 2 sigma^2.
    Dividing by sqrt(2) puts the scale back to sigma.
    Edges and texture make this estimate too large, because those
    differences are not pure noise.

    f: noisy image, shape (H, W)
    returns one non-negative float

    A single-column image has no horizontal pair, so the estimate is 0.
    """
    image = np.asarray(f, dtype=np.float64)
    usable = 2 * (image.shape[1] // 2)
    if usable < 2:
        return 0.0
    differences = (image[:, 1:usable:2] - image[:, :usable:2]) / np.sqrt(2.0)
    centre = np.median(differences)
    mad = np.median(np.abs(differences - centre))
    return float(mad / _MAD_TO_SIGMA)


def denoise_adaptive(f, alpha, n_iter=200):
    """Baseline solver with a noise-adaptive lambda.

    f: noisy image, shape (H, W)
    alpha: prior strength, chosen on validation images, must be >= 0
    n_iter: same iteration cap the baseline uses
    returns (u, lam, sigma_hat)
        u has the same shape as f
        lam is the weight actually used
        sigma_hat is the estimate read from f

    lambda = 0 is the right answer when no noise is measured: the
    minimizer is f itself. chambolle() divides by lambda, so that
    case returns f and does not enter the loop.
    """
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and >= 0")
    sigma_hat = estimate_sigma(f)
    lam = float(alpha) * sigma_hat ** 2
    if lam <= 0.0:
        return np.array(f, dtype=np.float64, copy=True), 0.0, sigma_hat
    restored = chambolle(f, lam, n_iter=n_iter)
    return restored, lam, sigma_hat


def run_adaptive_checks():
    """The constant-image case that a zero estimate has to survive."""
    constant = np.full((3, 4), 0.4)
    restored, lam, sigma_hat = denoise_adaptive(constant, alpha=10.0, n_iter=5)
    assert sigma_hat == 0.0
    assert lam == 0.0
    assert np.allclose(restored, constant)

    # No horizontal neighbour exists, so there is nothing to measure.
    column = np.array([[0.2], [0.5], [0.9]])
    assert estimate_sigma(column) == 0.0
    print("adaptive checks passed")
