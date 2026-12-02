# Algorithm and the one change

Grayscale total-variation denoising. The long derivation is in [baseline_algorithm.md](baseline_algorithm.md). This note is the short version: what the code does, where the baseline and the modified method split, and why that split is the change.

Code: `src/baseline.py` and `src/modified.py`. The comparison command is `python run_experiments.py --config configs/final.json`. The table later in this note is the early three-seed check, not the final 20-image result. The final numbers are written to `results/`.

## What is being computed

A grayscale image \(f\) is a clean image plus independent Gaussian noise of standard deviation \(\sigma\). The clean image is not given to the algorithm. Denoising finds an image \(u\) close to \(f\) whose brightness changes are small in total, so isolated speckle goes away and a real edge can stay.

The quantity being minimized is

\[
F(u) = \frac12 \lVert u - f \rVert_F^2 + \lambda \, \mathrm{TV}(u).
\]

\(\mathrm{TV}(u)\) is the isotropic total variation: at each pixel, take the forward difference down and the forward difference right, then add the length of that pair. Differences that would run off the last row or last column are zero. \(\lambda > 0\) sets the trade-off. A larger \(\lambda\) allows \(u\) to leave \(f\) in order to become smoother.

The same minimizer is the maximum-a-posteriori image for Gaussian noise and a prior that prefers small TV. That argument gives the scaling used later: \(\lambda = \alpha \sigma^2\), where \(\alpha > 0\) is a constant strength of the prior. If the noise standard deviation doubles, the matching \(\lambda\) grows by four.

## The shared iteration

\(F\) is not differentiated directly, because TV is not smooth where the gradient is zero. Chambolle’s method keeps a dual field \(p = (p_1, p_2)\), one 2-vector per pixel, and recovers

\[
u = f - \lambda \, \mathrm{div}\, p.
\]

`chambolle` in `src/baseline.py` is the whole iteration:

1. Set \(p = 0\). The step size is \(\tau = 1/8\).
2. Repeat a fixed number of times (200 in `configs/final.json`):
   - \(g = \nabla(\mathrm{div}\, p - f/\lambda)\)
   - \(p \leftarrow (p + \tau g) / (1 + \tau \lVert g \rVert_2)\), with the length taken at each pixel and shared by the two components
3. Return \(u = f - \lambda \, \mathrm{div}\, p\).

The denominator keeps every dual vector inside the unit disk when \(p\) starts at zero. That constraint is what makes \(p\) a valid stand-in for the TV penalty. Both methods call this function. Nothing inside the loop was edited for the modification.

`run_checks` in `src/baseline.py` locks the implementation to the hand values in [baseline_algorithm.md](baseline_algorithm.md). For \(f = (0, 1)\) and \(\lambda = 1\), one iteration returns \((1/9,\ 8/9)\), and a long run returns \((1/2,\ 1/2)\).

## Where the change is, and why it is there

`denoise_baseline` and `denoise_adaptive` are the only two versions. Each one calls `chambolle`.

| | Baseline | Modified |
| --- | --- | --- |
| Function | `denoise_baseline(f, lam)` | `denoise_adaptive(f, alpha)` |
| What it passes into the solver | the given \(\lambda\), same for every image | \(\lambda = \alpha \hat\sigma^2\) |

\(\hat\sigma\) is computed in `estimate_sigma` in `src/modified.py`. Neighbouring pixels in a flat region differ by noise of variance \(2\sigma^2\). The code takes every other horizontal pair, divides by \(\sqrt{2}\), and turns the median absolute deviation into a standard deviation with the factor \(0.67449\). The clean image is not used. Edges and texture inflate \(\hat\sigma\), because those differences are not pure noise.

This is the right place to change because \(\lambda\) is the only parameter in \(F\) that the noise model ties to \(\sigma\). It is an input of the iteration, not a line inside it. Putting the rule in front of the shared solver means the comparison is one rule for choosing \(\lambda\), with the same updates, the same \(\tau\), and the same iteration count. Editing the dual step would be a different algorithm. The change is the noise-adaptive rule in `denoise_adaptive`.

\(\alpha\) is not estimated from the test image. `run_experiments.py`, using `configs/final.json`, picks that constant on the validation seeds and freezes it before the test images. The fixed baseline uses one weight for every noise level,

\[
\lambda_{\mathrm{fixed}} = \alpha \cdot (0.10)^2 = 0.10,
\]

which is the adaptive formula evaluated as if the noise were the middle level and then never updated.

## Why this is an improvement

A single \(\lambda\) is the right amount of smoothing at one noise level only. `make_image` is called at \(\sigma \in \{0.05,\ 0.10,\ 0.20\}\). The data term’s weight relative to TV should track \(\sigma^2\), so a rule \(\lambda = \alpha \hat\sigma^2\) follows the noise from image to image without anyone handing it \(\sigma\). That is the improvement: the modified method is the baseline solver plus the regularization the observation model already implies.

The hypothesis has two sides.

- It should help when the test noise is not the level the fixed \(\lambda\) was chosen for. Too small a \(\lambda\) leaves speckle. Too large a \(\lambda\) flattens real edges.
- It should hurt when \(\hat\sigma\) is a bad reading of the noise. A checkerboard, or any image whose variation is mostly texture, makes neighbour differences large, so \(\hat\sigma\) is high, \(\lambda\) is high, and real structure is removed. That image is `make_stress_image` in `src/data.py`.

The early check below used `make_image` from `src/data.py`, three seeds, 200 iterations, and mean squared error against the clean image (smaller is better):

| \(\sigma\) | noisy MSE | fixed \(\lambda = 0.10\) | adaptive | \(\hat\sigma\) | adaptive \(\lambda\) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.00251 | 0.00021 | 0.00032 | 0.051 | 0.026 |
| 0.10 | 0.01003 | 0.00043 | 0.00043 | 0.102 | 0.103 |
| 0.20 | 0.04012 | 0.00507 | 0.00238 | 0.202 | 0.409 |

Both methods beat the noisy image at every level. At \(\sigma = 0.10\), \(\hat\sigma\) recovers the true noise and the two \(\lambda\) values agree, so the errors agree. At \(\sigma = 0.20\) the fixed weight is still \(0.10\), which is too weak, and the adaptive error is about half. At \(\sigma = 0.05\) the adaptive weight drops to about \(0.026\) and the error is a little worse than the fixed weight. These shapes are piecewise constant, so a slightly strong \(\lambda\) still reduces error. The gain at the loud noise level is the result the rule was built for. The small loss at the quiet level is the trade-off, and it is visible in the same table.

That table is an early look at the rule, three seeds, with \(\alpha = 10\) not yet chosen on held-out images. The comparison that counts is `configs/final.json`: validation seeds 100–109 choose \(\alpha\), test seeds 1000–1019 score both methods, and seeds 2000–2019 are the checkerboard stress set. Those numbers are written to `results/`, not copied into this note.
