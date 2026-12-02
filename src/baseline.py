"""Baseline isotropic total-variation denoising.

This is Chambolle's dual fixed-point iteration for a grayscale image.
Lambda is an argument. Nothing in this file estimates the noise.

The objective being approximated is

    F(u) = 0.5 * ||u - f||^2 + lambda * TV(u)

and the image is recovered by

    u = f - lambda * div(p).

The adaptive rule lives in src/modified.py and calls chambolle().
"""

import numpy as np

# Largest step the 2D forward-difference scheme guarantees.
TAU = 1.0 / 8.0


def grad(u):
    """Forward differences. Shape of each array is the same as u.

    The last row of the vertical difference stays zero.
    The last column of the horizontal difference stays zero.
    """
    a = np.zeros_like(u)
    b = np.zeros_like(u)
    a[:-1] = u[1:] - u[:-1]            # vertical, rows
    b[:, :-1] = u[:, 1:] - u[:, :-1]   # horizontal, columns
    return a, b


def div(a, b):
    """Divergence of a vector field. Negative adjoint of grad.

    a and b have shape (H, W). The result has the same shape.
    """
    out = np.zeros_like(a)
    out[:-1] += a[:-1]
    out[1:] -= a[:-1]
    out[:, :-1] += b[:, :-1]
    out[:, 1:] -= b[:, :-1]
    return out


def tv(u):
    """Isotropic total variation: sum of the gradient lengths.

    u has shape (H, W). The return value is one scalar.
    """
    a, b = grad(np.asarray(u, dtype=np.float64))
    return float(np.sum(np.sqrt(a * a + b * b)))


def _validate(f, lam, tau, n_iter):
    """Reject inputs the iteration is not defined for."""
    if f.ndim != 2 or f.shape[0] < 1 or f.shape[1] < 1:
        raise ValueError("f must be a non-empty 2D image")
    if not np.all(np.isfinite(f)):
        raise ValueError("f must contain only finite values")
    if not np.isfinite(lam) or lam <= 0.0:
        raise ValueError("lambda must be finite and > 0")
    # 1/8 is exact in float64, so the upper end compares cleanly.
    if not np.isfinite(tau) or tau <= 0.0 or tau > TAU:
        raise ValueError("tau must be in (0, 1/8]")
    if int(n_iter) != n_iter or int(n_iter) < 0:
        raise ValueError("n_iter must be an integer >= 0")


def chambolle(f, lam, n_iter=200, tau=TAU, return_state=False):
    """Run the dual fixed-point iteration. Does not modify f.

    f: noisy image, shape (H, W)
    lam: smoothing weight, must be > 0
    n_iter: fixed iteration count. Zero returns f itself.
    tau: dual step, default 1/8
    return_state: when True, also return the final dual field (p1, p2)

    returns u, shape (H, W). With return_state, returns (u, p1, p2).
    """
    f_in = np.asarray(f)
    _validate(f_in, lam, tau, n_iter)
    # Copy so the caller's array is unchanged, and so the arithmetic is float64.
    image = np.array(f_in, dtype=np.float64, copy=True)
    p1 = np.zeros_like(image)
    p2 = np.zeros_like(image)

    for _ in range(int(n_iter)):
        # g = grad(div p - f / lambda). One length is shared by both components.
        g1, g2 = grad(div(p1, p2) - image / lam)
        length = np.sqrt(g1 * g1 + g2 * g2)
        denom = 1.0 + tau * length
        p1 = (p1 + tau * g1) / denom
        p2 = (p2 + tau * g2) / denom

    restored = image - lam * div(p1, p2)
    if return_state:
        return restored, p1, p2
    return restored


def denoise_baseline(f, lam, n_iter=200):
    """Baseline. lambda is chosen outside and does not depend on f.

    f: noisy image, shape (H, W)
    lam: fixed smoothing weight
    returns u, shape (H, W)
    """
    return chambolle(f, lam, n_iter=n_iter)


def run_checks():
    """Hand values and invariants. Raises AssertionError if the solver is wrong.

    The fractions come from docs/baseline_algorithm.md, section 9.
    They are not produced by a second copy of the loop.
    """
    column = np.array([[0.0], [1.0]])
    one_step = denoise_baseline(column, lam=1.0, n_iter=1)
    assert np.allclose(one_step, [[1.0 / 9.0], [8.0 / 9.0]], atol=1e-12)

    # lambda = 1 flattens this jump. lambda = 1/4 shrinks it to height 1/2.
    flattened = denoise_baseline(column, lam=1.0, n_iter=4000)
    shrunk = denoise_baseline(column, lam=0.25, n_iter=4000)
    assert np.allclose(flattened, [[0.5], [0.5]], atol=1e-6)
    assert np.allclose(shrunk, [[0.25], [0.75]], atol=1e-6)

    # A constant image has zero gradient, so it must come back unchanged.
    constant = np.full((3, 4), 0.4)
    original_constant = constant.copy()
    held = denoise_baseline(constant, lam=1.0, n_iter=10)
    assert np.allclose(held, original_constant)
    assert np.array_equal(constant, original_constant)

    # One iteration: finite, same shape, same mean, input untouched, dual length <= 1.
    rng = np.random.default_rng(0)
    sample = rng.normal(size=(5, 6))
    original_sample = sample.copy()
    restored, p1, p2 = chambolle(sample, lam=0.3, n_iter=1, return_state=True)
    assert restored.shape == sample.shape
    assert np.all(np.isfinite(restored))
    assert np.allclose(restored.mean(), original_sample.mean(), atol=1e-10)
    assert np.array_equal(sample, original_sample)
    dual_length = np.sqrt(p1 * p1 + p2 * p2)
    assert np.all(dual_length <= 1.0 + 1e-12)

    # A tiny lambda leaves the data term in charge, so u stays near f.
    weak = denoise_baseline(original_sample, lam=1e-8, n_iter=30)
    assert np.allclose(weak, original_sample, atol=1e-5)

    try:
        denoise_baseline(original_sample, lam=0.0, n_iter=1)
    except ValueError:
        pass
    else:
        raise AssertionError("lambda = 0 should be rejected")

    print("baseline checks passed")
