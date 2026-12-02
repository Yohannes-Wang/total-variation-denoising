"""Synthetic images from the course guide, plus one textured stress case.

Both generators draw the clean scene first, then add Gaussian noise.
The noise is not clipped. Clipping would change the observation model.
The clean image is returned only so the caller can score the result.
Do not pass it into the denoiser.
"""

import numpy as np


def _scene(rng, size):
    """Flat background, four rectangles, two disks. Values are in about [0, 1]."""
    clean = np.full((size, size), 0.15)
    yy, xx = np.mgrid[:size, :size]
    for _ in range(4):
        row, col = rng.integers(0, size - 20, size=2)
        height, width = rng.integers(10, 22, size=2)
        clean[row:row + height, col:col + width] = rng.uniform(0.3, 0.9)
    for _ in range(2):
        cy, cx = rng.integers(15, size - 15, size=2)
        radius = rng.integers(6, 14)
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2
        clean[mask] = rng.uniform(0.3, 0.9)
    return clean


def _with_noise(rng, clean, sigma):
    """Additive N(0, sigma^2) noise. sigma = 0 returns a copy of clean."""
    if sigma == 0.0:
        return clean.copy()
    return clean + sigma * rng.normal(size=clean.shape)


def make_image(seed, size=96, sigma=0.1):
    """Rectangles and disks, then additive Gaussian noise.

    seed: integer used by numpy's default_rng
    size: height and width, in pixels. Use at least 32.
    sigma: noise standard deviation, in brightness units
    returns (clean, noisy), each shape (size, size)
    """
    rng = np.random.default_rng(seed)
    clean = _scene(rng, size)
    noisy = _with_noise(rng, clean, sigma)
    return clean, noisy


def make_stress_image(seed, size=96, sigma=0.2):
    """Same scene as make_image, with a checkerboard written over one block.

    Total variation prefers a small gradient length, so this texture is
    the case where a large lambda is expected to erase real structure.
    The block is part of the clean image, then noise is added.

    returns (clean, noisy), each shape (size, size)
    """
    rng = np.random.default_rng(seed)
    clean = _scene(rng, size)
    row0 = size // 5
    col0 = size // 5
    height = size // 3
    width = size // 3
    yy, xx = np.mgrid[row0:row0 + height, col0:col0 + width]
    # Two brightness levels, alternating by pixel. This is signal, not noise.
    clean[row0:row0 + height, col0:col0 + width] = ((yy + xx) % 2) * 0.6 + 0.2
    noisy = _with_noise(rng, clean, sigma)
    return clean, noisy
