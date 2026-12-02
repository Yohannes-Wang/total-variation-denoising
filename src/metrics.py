"""Scores for one image, and a mean with a 95% interval across images.

An image is one case. Pixels inside an image are not separate experiments.
"""

import numpy as np

from src.baseline import tv


def mse(restored, clean):
    """Mean squared error. Smaller is better.

    restored and clean have the same shape. Returns one float.
    """
    restored = np.asarray(restored, dtype=np.float64)
    clean = np.asarray(clean, dtype=np.float64)
    return float(np.mean((restored - clean) ** 2))


def psnr(restored, clean):
    """Peak signal-to-noise ratio in decibels, for a data range of 1.

    PSNR = 10 log10(1 / MSE). Larger is better.
    Exact recovery returns +inf.
    """
    error = mse(restored, clean)
    if error == 0.0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / error))


def objective(u, f, lam):
    """The quantity the solver is trying to make small.

    F(u) = 0.5 * ||u - f||^2 + lambda * TV(u).
    The factor 1/2 matches the course form of F. Keep it.
    u and f have shape (H, W). Returns one float.

    F(f) is the noisy image scored at the same lambda.
    The dual iteration does not promise that F falls at every step.
    Compare the final F(u) with F(f) only.
    """
    u = np.asarray(u, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    data_term = 0.5 * float(np.sum((u - f) ** 2))
    return data_term + float(lam) * tv(u)


def mean_ci(values):
    """Mean and a normal 95% interval. One entry of values is one image.

    returns (mean, low, high)
    With fewer than two images the interval collapses to the mean.
    The half-width is 1.96 * sample_std / sqrt(n), with ddof = 1.
    """
    values = np.asarray(list(values), dtype=np.float64)
    n = int(values.size)
    if n == 0:
        raise ValueError("mean_ci needs at least one value")
    centre = float(np.mean(values))
    if n < 2:
        return centre, centre, centre
    standard_error = float(np.std(values, ddof=1) / np.sqrt(n))
    half = 1.96 * standard_error
    return centre, centre - half, centre + half
