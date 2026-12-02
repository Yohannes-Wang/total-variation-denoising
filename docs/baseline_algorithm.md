# Baseline algorithm: isotropic total-variation denoising

This note is the contract for the baseline only. The code is `src/baseline.py`. The notation, boundary convention, update, stopping rule, and checks below are the ones that file implements.

| Code | What it fixes |
| --- | --- |
| `grad`, `div`, `tv`, `chambolle` in `src/baseline.py` | Forward differences, the fixed-point update, \(\tau = 1/8\), and recovery of \(u\). |
| `run_checks` in `src/baseline.py` | The hand values in Section 9 and the invariants in Section 8. |
| `objective` in `src/metrics.py` | \(F(u)\). It is not called inside the dual update. |
| `denoise_adaptive` in `src/modified.py` | Not part of the baseline. Named here only to mark what `chambolle` must not do. |

---

## 1. Problem

A grayscale image is a rectangle of brightness values. The clean image \(u\) is unknown. The algorithm sees only a noisy observation \(f\) of the same size, and a smoothing weight \(\lambda > 0\).

Denoising should remove small random fluctuations and keep genuine jumps in brightness. Squared-gradient smoothing (discrete heat flow / Tikhonov) penalizes a jump of height \(h\) by something proportional to \(h^2\), so one sharp edge costs more than many small steps with the same total rise. Isotropic total variation penalizes the size of the change, not its square, so a sharp edge can survive.

The baseline computes an approximation of the unique minimizer of the convex objective in Section 4. It does not classify edges, estimate \(\sigma\) inside the iteration, or look at the clean image.

## 2. Notation

Indices start at zero, matching NumPy. Pixel \((i, j)\) is row \(i\), column \(j\).

| Symbol | Meaning | Shape / type |
| --- | --- | --- |
| \(H, W\) | Number of rows and columns | Positive integers |
| \(u\) | Unknown clean image, and later the reconstruction | Real array \(H \times W\) |
| \(f\) | Observed noisy image. Algorithm input. | Real array \(H \times W\) |
| \(\varepsilon_{ij}\) | Noise at one pixel | Scalar |
| \(\sigma\) | Noise standard deviation. Used to *describe* the model. Not an input of the iteration. | \(\sigma > 0\) |
| \(D_1 u, D_2 u\) | Forward differences along rows and along columns | Each \(H \times W\) |
| \(\nabla u = (D_1 u, D_2 u)\) | Discrete gradient, a pair at every pixel | Two arrays |
| \(\mathrm{TV}(u)\) | Isotropic total variation | Scalar |
| \(\lambda\) | Regularization weight. Larger \(\lambda\) allows a larger departure from \(f\) and produces a smoother \(u\). | \(\lambda > 0\) |
| \(F(u)\) | Objective to minimize | Scalar |
| \(p = (p_1, p_2)\) | Dual vector field. One 2-vector per pixel. | Two arrays \(H \times W\) |
| \(\mathrm{div}\, p\) | Discrete divergence, the negative adjoint of \(\nabla\) | \(H \times W\) |
| \(k\) | Iteration index | Integer, \(k \ge 0\) |
| \(g^k = (g_1, g_2)\) | Dual search direction at iteration \(k\) | Two arrays \(H \times W\) |
| \(\tau\) | Dual step size | Fixed at \(1/8\) for this baseline |
| \(\lVert \cdot \rVert_F\) | Frobenius norm, \(\sqrt{\sum_{i,j} (\cdot)_{ij}^2}\) | Scalar |
| \(\lVert (a, b) \rVert_2\) | Euclidean length of one pixel’s pair, \(\sqrt{a^2 + b^2}\) | Scalar per pixel |

Units are brightness units of \(f\). The images from `make_image` in `src/data.py` use a nominal clean range near \([0, 1]\), but the iteration itself does not assume that range and must not clip.

## 3. Observation model, and where it fails

The observation model used by `make_image` is independent additive Gaussian noise:

\[
f_{ij} = u_{ij} + \varepsilon_{ij}, \qquad \varepsilon_{ij} \sim \mathcal{N}(0, \sigma^2).
\]

Independent means the noise values at different pixels are separate draws. \(\mathcal{N}(0, \sigma^2)\) is a normal distribution with mean 0 and variance \(\sigma^2\).

**Assumption used by the objective.** The squared term \(\tfrac12 \lVert u - f \rVert_F^2\) is the negative log-likelihood of that Gaussian model, up to an additive constant. The TV term is a structural preference: images whose discrete gradient has small total length are preferred. A preference proportional to \(\exp[-\alpha \, \mathrm{TV}(u)]\) with \(\alpha > 0\), multiplied into a Gaussian likelihood and scaled by \(\sigma^2\), gives the same minimizer with

\[
\lambda = \alpha \sigma^2.
\]

So \(\lambda\) is not a step size. It is the trade-off between trusting \(f\) and preferring a small TV. If the noise standard deviation doubles and \(\alpha\) stays fixed, the matching \(\lambda\) grows by a factor of four, because variance grows by four.

**Where the assumption fails.** The Gaussian data term is a poor model for salt-and-pepper noise, for noise whose size depends on brightness, and for noise that is correlated across pixels. The TV preference fails in a different way: a checkerboard or any other real texture has a large TV, so a \(\lambda\) large enough to remove strong noise will also flatten that texture. Synthetic success on rectangles and disks is not evidence that texture is preserved. That textured case is a required stress test of the *experiment*, not a special case inside the iteration.

The TV penalty does not by itself fix the mean of \(u\): adding a constant does not change \(\nabla u\). On a finite image the squared data term removes that freedom. \(F\) is strictly convex, so the minimizer is unique.

## 4. Discrete operators and the boundary convention

Use forward differences. Differences that would read past the last row or last column are zero:

\[
(D_1 u)_{ij} =
\begin{cases}
u_{i+1,j} - u_{ij}, & i < H - 1, \\
0, & i = H - 1,
\end{cases}
\qquad
(D_2 u)_{ij} =
\begin{cases}
u_{i,j+1} - u_{ij}, & j < W - 1, \\
0, & j = W - 1.
\end{cases}
\]

The isotropic total variation is the sum of the lengths of those pairs, not the sum of absolute components:

\[
\mathrm{TV}(u) = \sum_{i,j} \sqrt{(D_1 u)_{ij}^2 + (D_2 u)_{ij}^2}.
\]

The sum includes the trailing boundary, where the new difference is zero and that pixel contributes nothing. Anisotropic TV, \(\sum_{i,j} \big( |(D_1 u)_{ij}| + |(D_2 u)_{ij}| \big)\), is a different objective and is not the baseline.

Divergence is fixed by the identity

\[
\langle \nabla u,\, p \rangle = - \langle u,\, \mathrm{div}\, p \rangle,
\]

where \(\langle a, b \rangle\) is the sum of entrywise products. With the forward differences above, this identity forces

\[
\begin{aligned}
(\mathrm{div}\, p)_{ij}
&= \big(p_{1,ij} - p_{1,i-1,j}\big) + \big(p_{2,ij} - p_{2,i,j-1}\big),
\end{aligned}
\]

reading a component as zero when its index falls outside the array. `grad` and `div` in `src/baseline.py` are that pair:

```python
def grad(u):
    a, b = np.zeros_like(u), np.zeros_like(u)
    a[:-1] = u[1:] - u[:-1]
    b[:, :-1] = u[:, 1:] - u[:, :-1]
    return a, b

def div(a, b):
    out = np.zeros_like(a)
    out[:-1] += a[:-1]
    out[1:] -= a[:-1]
    out[:, :-1] += b[:, :-1]
    out[:, 1:] -= b[:, :-1]
    return out
```

Do not switch to backward differences, periodic boundaries, or NumPy’s `gradient`. The pair above is the one `chambolle` calls. `grad(div(p))` is not a multiple of \(p\); the operators are adjoints, not inverses.

Two facts used in the checks follow from this `div`:

- Every difference \(p_{1,ij}\) with \(i < H-1\) is added once and subtracted once. The same cancellation holds for \(p_2\). Therefore \(\sum_{i,j} (\mathrm{div}\, p)_{ij} = 0\) for every \(p\).
- On the last row, `grad` writes \(D_1 = 0\). On the last column it writes \(D_2 = 0\). If those dual entries start at zero, the update in Section 6 keeps them at zero. Store full \(H \times W\) arrays anyway, so shapes stay simple.

## 5. Objective

\[
\min_u F(u), \qquad F(u) = \frac12 \lVert u - f \rVert_F^2 + \lambda \, \mathrm{TV}(u).
\]

Expanded,

\[
\lVert u - f \rVert_F^2 = \sum_{i,j} (u_{ij} - f_{ij})^2.
\]

The factor \(\tfrac12\) does not move the minimizer. It is the same convention as a Gaussian negative log-likelihood. Keep it when you report \(F\), and say so, because dropping it doubles the data term relative to \(\lambda\).

Chambolle’s paper often writes the equivalent problem

\[
\min_u \; \mathrm{TV}(u) + \frac{1}{2\lambda} \lVert u - f \rVert_F^2.
\]

Dividing \(F\) by \(\lambda > 0\) produces that expression. The minimizer is the same, and the \(\lambda\) in the iteration below is this same \(\lambda\).

There is no closed form for \(u\) on a 2D grid. The scalar TV is also not differentiable at a pixel whose discrete gradient is the zero pair, which is exactly the flat region a denoiser is supposed to produce. The baseline does not difference \(F\) directly. It runs a fixed-point iteration on an auxiliary field \(p\), then recovers \(u\) from \(p\).

### Dual picture, only as far as the code needs it

Isotropic TV is a support function of the unit disk at each pixel. For a vector field whose every pixel satisfies \(\lVert p_{ij} \rVert_2 \le 1\),

\[
\mathrm{TV}(u) = \sup_p \langle \nabla u, p \rangle = \sup_p \big( -\langle u, \mathrm{div}\, p \rangle \big).
\]

The supremum is attained by aligning \(p_{ij}\) with \(\nabla u\) where the gradient is nonzero, and by any disk vector where the gradient is zero. Substituting the support function and minimizing in \(u\) produces the reconstruction used by the algorithm:

\[
u = f - \lambda \, \mathrm{div}\, p,
\]

with \(p\) feasible (\(\lVert p_{ij} \rVert_2 \le 1\) everywhere). The iteration’s job is to drive \(p\) toward a dual solution. At a solution, \(p_{ij}\) has length 1 where the reconstructed gradient is nonzero, and the pair \((u, p)\) is consistent with the subdifferential of TV. The code does not form that subdifferential explicitly.

Because the unit disk is symmetric, the set of divergences and the set of negative divergences describe the same dual ball. The signs in `div`, in \(g^k\), and in \(u = f - \lambda \, \mathrm{div}\, p\) belong together. Flipping only one of them moves the iteration away from the minimizer.

## 6. The iteration

**Inputs.** \(f \in \mathbb{R}^{H \times W}\), \(\lambda > 0\), step \(\tau = 1/8\), and a stopping setting from Section 7.

**State.** \(p^0 = (0, 0)\). The zero field is required, not merely convenient: the denominator below keeps every \(\lVert p_{ij} \rVert_2 \le 1\) when the field starts inside that disk, and the proof starts from length zero.

**One iteration.** Given \(p^k\),

\[
g^k = \nabla \Big( \mathrm{div}\, p^k - \frac{f}{\lambda} \Big).
\]

At each pixel, write \(g^k_{ij}\) for the pair \(\big(g^k_{1,ij},\, g^k_{2,ij}\big)\) and update that pair by

\[
p^{k+1}_{ij} = \frac{ p^k_{ij} + \tau \, g^k_{ij} }{ 1 + \tau \, \lVert g^k_{ij} \rVert_2 }.
\]

The two components share one denominator. The division is componentwise across pixels and is not a matrix division. \(\lVert g^k_{ij} \rVert_2 = 0\) is safe, because the denominator is then 1.

**Recover the image** from the field you actually return:

\[
u = f - \lambda \, \mathrm{div}\, p.
\]

If the loop stops at \(p^{k+1}\), the matching image is \(u^{k+1} = f - \lambda \, \mathrm{div}\, p^{k+1}\). Do not reuse a divergence computed from an older \(p\).

### Pseudocode

```text
baseline_tv(f, lam, tau=1/8, n_iter):
    require f 2-dimensional, finite, lam > 0, 0 < tau <= 1/8, n_iter >= 0
    p1 <- zeros_like(f)
    p2 <- zeros_like(f)
    repeat n_iter times:
        g1, g2 <- grad( div(p1, p2) - f/lam )
        n <- sqrt(g1^2 + g2^2)          # per pixel
        p1 <- (p1 + tau*g1) / (1 + tau*n)
        p2 <- (p2 + tau*g2) / (1 + tau*n)
    u <- f - lam * div(p1, p2)
    return u                            # do not modify f
```

`n_iter = 0` returns \(u = f\), which is the correct state before any dual step.

### Why the denominator is part of the method

If \(\lVert p_{ij} \rVert_2 \le 1\), the triangle inequality gives

\[
\lVert p_{ij} + \tau g_{ij} \rVert_2
\le \lVert p_{ij} \rVert_2 + \tau \lVert g_{ij} \rVert_2
\le 1 + \tau \lVert g_{ij} \rVert_2,
\]

so the quotient has length at most 1. Starting from \(p^0 = 0\), every later field stays in the dual disk. That constraint is what makes \(\mathrm{div}\, p\) a valid TV subgradient direction.

`chambolle` uses this fixed-point form only. In particular, the baseline is not the projected step

\[
p \leftarrow \frac{p + \tau g}{\max\big(1,\, \lVert p + \tau g \rVert_2\big)},
\]

and it is not a projection applied after an unconstrained gradient step. Those are other dual algorithms. They can converge to a minimizer of the same \(F\), but they are not this fixed-point method, and they must not be substituted and still called the baseline. The practical difference is the denominator: \(1 + \tau \lVert g \rVert_2\), using the length of \(g\), not the length of \(p + \tau g\).

### Step size

For this 2D forward-difference pair, the squared operator norm of \(\nabla\) is at most 8. Chambolle’s convergence argument for the fixed-point map needs

\[
0 < \tau \le \frac18.
\]

The baseline uses the upper endpoint \(\tau = 1/8\). A smaller positive \(\tau\) is still convergent and is a useful debugging variant, but it is not the default, and comparison runs must use the same \(\tau\) for the same number of iterations. A value above \(1/8\) is outside the guarantee and is not part of the baseline.

Each iteration applies `div`, then `grad`, then an elementwise scaling. The arithmetic per iteration is proportional to \(HW\). Storage is two dual arrays plus the image, also proportional to \(HW\).

## 7. Initialization, stopping, safeguards

| Choice | Baseline rule |
| --- | --- |
| Dual initialization | \(p_1 = p_2 = 0\), dtype float64. |
| Primal initialization | No separate \(u^0\). The image is recovered from \(p\). Before any iteration the recovery is \(f\). |
| Step | \(\tau = 1/8\). |
| Deterministic tests | A fixed iteration count, so a test asserts an exact array. |
| Experiments | A documented relative-change rule is allowed, always with a maximum iteration cap. The cap is part of the method settings. |
| Optimality | A small update does not prove that \(u\) minimizes \(F\). Report the iteration count together with the error. |
| Input image | Read-only. The function returns a new array. |

**Relative-change rule, if a later run stops early.** `run_experiments.py` does not use it. The configs stop at a fixed iteration count. The definition, if it is switched on, is as follows. Let \(u^{k}\) be the recovery after \(k\) updates, and let \(\varepsilon_{\mathrm{rel}} = 10^{-12}\). Define

\[
\delta_k = \frac{ \lVert u^{k} - u^{k-1} \rVert_F }{ \max\big( \lVert u^{k} \rVert_F,\, \varepsilon_{\mathrm{rel}} \big) }.
\]

Stop when \(\delta_k < \mathrm{tol}\) or when \(k\) reaches the cap. Record \(k\), \(\mathrm{tol}\), and the cap. Do not choose \(\mathrm{tol}\) using the clean test image.

The primal objective need not fall at every dual iteration. You may log \(F(u^k)\) as a diagnostic. `run_experiments.py` records the **final** \(F(u)\) and \(F(f)\) through `objective` in `src/metrics.py`. That is not a claim that the sequence \(\{F(u^k)\}\) is monotone.

**Safeguards.**

- Reject a non-finite \(f\), a non-positive \(\lambda\), a \(\tau\) outside \((0, 1/8]\), and an array that is not 2D.
- Do not divide by \(\lambda\) until \(\lambda > 0\) has been checked.
- Do not clip \(f\) or \(u\). Clipping would replace the Gaussian model.
- Do not add a small number under the dual denominator. It is already at least 1.
- A \(1 \times 1\) image has \(\nabla f = 0\) and \(\mathrm{div}\, p = 0\), so \(u = f\) at every iteration. That is the correct minimizer: there is no interior edge to shrink.
- Empty arrays are not a test case. Require \(H \ge 1\) and \(W \ge 1\).

\(\lambda\) is an argument of `denoise_baseline`. Choosing it is done in `run_experiments.py`, outside this function. Estimating \(\sigma\) from \(f\) is `estimate_sigma` in `src/modified.py`. That function is not called by the baseline.

## 8. Invariants

These hold for the algorithm as written, including at iterates that have not converged.

1. **Dual feasibility.** \(\sqrt{p_{1,ij}^2 + p_{2,ij}^2} \le 1\) at every pixel, up to roundoff.
2. **Mean preservation.** \(\sum_{i,j} u_{ij} = \sum_{i,j} f_{ij}\), because \(u - f = -\lambda \, \mathrm{div}\, p\) and the divergence sums to zero. “Up to roundoff” means floating-point summation, not a tolerance in the mathematics.
3. **Constants stay constant.** If \(f_{ij} = c\) for every pixel, then \(\nabla(f/\lambda) = 0\), so \(g^k = 0\), \(p^k\) stays 0, and \(u = f\). This is also the unique minimizer: the data term is already zero and TV cannot be negative.
4. **No mutation.** After the call, the input buffer equals the array that was passed in.
5. **Shape.** \(u\) has shape \((H, W)\) and a floating dtype.

Item 3, preservation of a constant image, is asserted by `run_checks` in `src/baseline.py`. Items 1, 2, and 4 are asserted in the same function.

## 9. Hand-computable check

Take a column of two pixels, so \(H = 2\), \(W = 1\), \(f = \begin{bmatrix} 0 \\ 1 \end{bmatrix}\), \(\lambda = 1\), \(\tau = 1/8\). Only the vertical difference exists. TV\((u) = |u_{10} - u_{00}|\).

The mean of any recovery is \(1/2\). For a two-pixel signal the minimizer can be computed by hand. Let \(d = u_{10} - u_{00}\). Mean preservation forces \(u = (1/2 - d/2,\; 1/2 + d/2)\), and

\[
F = \Big(\frac12 - \frac d2\Big)^2 + \lambda |d|
\]
for the values of \(d\) that stay between the data values. The unconstrained stationary point \(d = 1 - 2\lambda\) lies in \((0, 1)\) only when \(\lambda < 1/2\). When \(\lambda \ge 1/2\) the minimizer is the constant image \(d = 0\), here \(u = (1/2, 1/2)\), with \(F(u) = 1/4\). The noisy image has \(F(f) = 1\).

**First iteration, exact arithmetic.** \(p^0 = 0\), so \(\mathrm{div}\, p^0 - f/\lambda = (0, -1)\). Then \(g_1 = (-1, 0)\), \(g_2 = (0, 0)\).

\[
p^1_{1,00} = \frac{0 + (1/8)(-1)}{1 + (1/8)(1)} = -\frac19, \qquad p^1_{1,10} = 0.
\]

\[
\mathrm{div}\, p^1 = \begin{bmatrix} -1/9 \\ 1/9 \end{bmatrix}, \qquad
u^1 = f - \mathrm{div}\, p^1 = \begin{bmatrix} 1/9 \\ 8/9 \end{bmatrix}.
\]

A unit test can compare this \(u^1\) with a tight absolute tolerance (for example \(10^{-12}\) in float64).

**Many iterations.** With \(\lambda = 1\) the field converges to \(p_{1,00} = -1/2\) and \(u = (1/2, 1/2)\). With \(\lambda = 1/4 < 1/2\) it converges to \(p_{1,00} = -1\) and \(u = (1/4, 3/4)\), which is the hand solution \(d = 1 - 2\lambda = 1/2\). These two limits check both regimes of the scalar problem: full flattening, and a shrunk but nonzero jump. They also check the sign of \(u = f - \lambda \, \mathrm{div}\, p\). The opposite recovery \(f + \lambda \, \mathrm{div}\, p\) fails both limits.

A constant array, for example \(3 \times 4\) filled with \(0.4\), must be unchanged after any positive iteration count, with \(p\) still zero. A non-constant array must keep its mean after one iteration and after many.

## 10. What the implementation must expose

Suggested function, names free to match the repository style:

| Item | Contract |
| --- | --- |
| `f` | Float array, shape `(H, W)`. Not written to. |
| `lam` | Python float, \(\lambda > 0\). |
| `tau` | Default `0.125`. |
| `n_iter` | Used by tests. |
| `tol`, `max_iter` | Used by experiments if early stopping is on. Ignoring them in the fixed-count path is correct. |
| Return `u` | Shape `(H, W)`, the recovery from the final \(p\). |
| Optional diagnostics | Iteration count, final \(\delta_k\), final \(F(u)\), and the final \((p_1, p_2)\). Keep these off the required return path so tests can compare images directly. |

Helper functions `grad`, `div`, and an objective function `F(u, f, lam)` should be callable on their own. The objective helper is for tests and for the final-versus-noisy comparison. It is not called inside the dual update.

**Correctness versus model validity.** A passed constant-image test shows that the operators and the recovery agree. It does not show that TV is a good model of a photograph. Keep those claims separate in the report.

## 11. Worked numerical convention for later tests

When a test builds an expected array by repeating the same formulas, it can hide a shared bug. Prefer checks with an independent expected value:

| Check | Independent expected value |
| --- | --- |
| One iteration of Section 9 | \(u = (1/9, 8/9)\) from fractions, not from a second copy of the loop. |
| \(\lambda = 1\), many iterations, same \(f\) | \(u \to (1/2, 1/2)\). |
| \(\lambda = 1/4\), many iterations, same \(f\) | \(u \to (1/4, 3/4)\). |
| Constant \(f\) | \(u = f\) exactly, apart from a zero difference. |
| Random finite \(f\), one iteration | `np.mean(u) == np.mean(f)` within roundoff; `f` unchanged; dual length \(\le 1 + 10^{-12}\). |
| \(\lambda\) very small, fixed large iteration count | \(u\) close to \(f\), because the data term dominates. This is a limit check, not a proof. |

Use the same \(\tau\), the same \(\lambda\), and the same iteration budget when this baseline is later compared with the modification. The baseline file stays as it was when that comparison starts.

## 12. Boundary of this baseline

In scope: one grayscale array, isotropic TV, the dual fixed-point iteration, fixed \(\tau = 1/8\), \(\lambda\) supplied by the caller, fixed-count and optional relative-change stopping.

Out of scope for `chambolle`:

- Color, 3D, inpainting, or deblurring.
- Anisotropic TV and the componentwise projection onto \([-1, 1]\).
- Replacing the denominator by the projected-gradient form in Section 6.
- A call to a ready-made TV solver as the assessed implementation. An external solver may be used only as a cited, clearly separated check.
- Estimating \(\sigma\), setting \(\lambda = c \sigma^2\), or any other adaptive rule. That is the modification, implemented beside this baseline, not inside it.
- Choosing \(\lambda\) with knowledge of the clean test image.

The modification is `denoise_adaptive` in `src/modified.py`. The hypothesis, the case where it should help, and the case where it should hurt are in `docs/algorithm_and_improvement.md`. None of that changes the update in Section 6.
