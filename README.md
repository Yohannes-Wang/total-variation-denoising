# Total-variation denoising

This is the image-processing project: grayscale denoising. The method is Chambolle’s dual fixed-point iteration for isotropic total variation (Chambolle, 2004). The modified method is the same iteration with one change: the smoothing weight is set from the noise level of each image,

\[
\lambda = \alpha \hat\sigma^2.
\]

The derivation of the baseline is in [docs/baseline_algorithm.md](docs/baseline_algorithm.md). The change, and why it sits in front of the solver rather than inside the loop, is in [docs/algorithm_and_improvement.md](docs/algorithm_and_improvement.md). Decisions made while building the comparison are in [docs/progress.md](docs/progress.md).

## What this is, and what changed

The observation is a clean image plus independent Gaussian noise. The code approximates the minimizer of

\[
F(u) = \frac12 \lVert u - f \rVert_F^2 + \lambda \, \mathrm{TV}(u).
\]

Paper: A. Chambolle, “An Algorithm for Total Variation Minimization and Applications,” *Journal of Mathematical Imaging and Vision* 20, 89–97, 2004. DOI [10.1023/B:JMIV.0000011325.36760.1e](https://doi.org/10.1023/B:JMIV.0000011325.36760.1e).

Reproduction scope: 2D grayscale denoising only. `grad` and `div` in [src/baseline.py](src/baseline.py) are forward differences, and the fixed-point update is \(p \leftarrow (p + \tau g)/(1 + \tau \lVert g \rVert_2)\), \(\tau = 1/8\). Inpainting, colour, and other applications in the paper are not implemented. A library TV solver is not used.

`denoise_baseline` takes \(\lambda\) as an argument. `denoise_adaptive` estimates \(\hat\sigma\) from the noisy image and passes \(\lambda = \alpha \hat\sigma^2\) into the same `chambolle` function. The loop, the step size, and the boundary convention are shared.

## Where the pieces are

| Piece | File |
| --- | --- |
| Baseline iteration `chambolle`, `grad`, `div`, checks | [src/baseline.py](src/baseline.py) |
| Modified method `denoise_adaptive` and `estimate_sigma` | [src/modified.py](src/modified.py) |
| Synthetic images, including the checkerboard stress image | [src/data.py](src/data.py) |
| MSE, PSNR, objective \(F\), mean and 95% interval | [src/metrics.py](src/metrics.py) |
| Both methods, tables, and figures | [run_experiments.py](run_experiments.py) |
| Smoke settings and final settings | [configs/smoke.json](configs/smoke.json), [configs/final.json](configs/final.json) |
| Written tables and figures | `results/` after a run |

There is no graphical interface. Figures are PNG files written by the experiment script.

## Tested environment

| | |
| --- | --- |
| Operating system | Windows 11 (10.0.26300), AMD64 |
| Python | 3.14.10, conda environment `CA_project` |
| Dependencies | NumPy 2.5.5, Matplotlib 3.11.2 |

Versions are pinned in [requirements.txt](requirements.txt).

## Install and run

```text
git clone https://github.com/Yohannes-Wang/total-variation-denoising
cd total-variation-denoising
```

The tag `v1.0-submission` is not on the repository, so the clone uses the default branch. Do not check out a tag that is not there.

Tested setup, Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_experiments.py --config configs/smoke.json
python run_experiments.py --config configs/final.json
```

On macOS or Linux the activate line is `source .venv/bin/activate`. That path was not run on the tested machine. The tested machine used the conda environment `CA_project` instead of `.venv`. The two `run_experiments.py` commands are the same either way.

There is no separate check script. Both commands run the checks first, then the images. Smoke is the quick example. Final is the full comparison. The script creates `results/` if it is missing.

Smoke runs the checks, then one \(48 \times 48\) image at \(\sigma = 0.10\) with \(\alpha = 10\) and 50 iterations. It finishes in a few seconds. It writes `results/metrics.csv`, `results/summary.csv`, `results/settings_used.json`, `results/example.png`, and `results/comparison.png`.

Final is the comparison. On the tested machine it finished in about 7 seconds. It overwrites `results/` and also writes `results/stress.png`. Validation on that run chose \(\alpha = 10\). The value from the latest run is in `results/settings_used.json`.

## What you should see

The checks print `baseline checks passed` and `adaptive checks passed`. If a check fails, the script raises `AssertionError` and stops before it writes `results/`.

Smoke then prints `alpha fixed by config: 10.0` and a one-row summary for the fixed method and the adaptive method. Those MSE values will not match the final table: the image is smaller and the iteration count is 50.

Final prints a validation MSE for each of \(\alpha \in \{1, 3, 10, 30, 100\}\) and the chosen value. The summary then has three noise levels, 20 images each, plus the stress rows. Smaller MSE is better. The paired columns on the adaptive row are adaptive MSE minus fixed MSE, so a negative number favours the adaptive rule. The interval is a normal 95% interval across images, \(1.96\, s / \sqrt{n}\).

These three figures are from the final command. `results/example.png` is test seed 1000 at the highest noise level in the config. `results/comparison.png` is MSE against \(\sigma\), and the bars are the 95% interval across images. `results/stress.png` is the first checkerboard image. Smoke does not write `stress.png`. The same numbers are in the CSV files. Runtime will not match exactly on another machine. The MSE columns should match up to ordinary floating-point roundoff. The iteration itself does not use randomness.

![Standard image, seed 1000, highest noise level in the final config.](results/example.png)

![Test MSE against noise level. Bars are a 95% interval across images.](results/comparison.png)

![Checkerboard stress image, first stress seed.](results/stress.png)

## Data, parameters, and limitations

`make_image` in [src/data.py](src/data.py) builds a flat background, four random rectangles, and two random disks, then adds unclipped Gaussian noise. `make_stress_image` writes a checkerboard onto one block of that clean image before adding noise.

| Role | Seeds | Used for |
| --- | --- | --- |
| Development | 0–4 | Reserved. The runner does not read them |
| Validation | 100–109 | Choosing \(\alpha\) only |
| Test | 1000–1019 | The reported comparison, 20 images at each noise level |
| Stress | 2000–2019 | Checkerboard, \(\sigma = 0.20\), 20 images |

Final uses \(\sigma \in \{0.05,\ 0.10,\ 0.20\}\), size \(96 \times 96\), and 200 iterations with \(\tau = 1/8\). The chosen \(\alpha\) is the validation candidate with the lowest mean MSE. Fixed \(\lambda\) is that \(\alpha\) times \(0.10^2\), then used at every noise level. Both methods see the same image, the same iteration cap, and the same \(\tau\). The clean image is used to score a result and to pick \(\alpha\) on the validation seeds. It is not passed to the solver, and it is not used to pick \(\alpha\) on the test seeds.

Each denoise call is timed once, after one untimed \(16 \times 16\) warm-up. The iteration is deterministic, so a repeat would re-time the same image rather than a new sample. Image generation is not on the clock. The adaptive call includes `estimate_sigma`, because that estimate is part of the change.

Limitations:

- 200 iterations are a cap, not a proof that \(u\) minimises \(F\). The CSV records \(F(u)\) and \(F(f)\) at the lambda that method used.
- Neighbour differences on edges and on the checkerboard inflate \(\hat\sigma\), so the adaptive lambda can be too large and real texture can be removed. That is what the stress set is for.
- The fixed weight cannot be right at every noise level. It is the ablation of the new rule, not a second adaptive method.
- The 95% interval treats images as the independent cases. It is a normal approximation, not a bootstrap.

## Citations and assistance

- A. Chambolle, “An Algorithm for Total Variation Minimization and Applications,” *Journal of Mathematical Imaging and Vision* 20, 89–97, 2004. The iteration and the \(1/8\) step-size bound. DOI [10.1023/B:JMIV.0000011325.36760.1e](https://doi.org/10.1023/B:JMIV.0000011325.36760.1e).
- D. L. Donoho and I. M. Johnstone, “Ideal spatial adaptation by wavelet shrinkage,” *Biometrika* 81, 425–455, 1994. The factor \(0.67449\) in `estimate_sigma`.

Cursor’s coding agent wrote most of the code. My part was the prompts, and understanding the algorithm and the requirements so the generated implementation was the correct one. No routine was copied from an open-source project. There is no separate interface to launch.
