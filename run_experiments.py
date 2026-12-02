"""Run both denoisers on the same images and write tables and figures.

Run from the project folder:

    python run_experiments.py --config configs/smoke.json
    python run_experiments.py --config configs/final.json

Smoke is the installation check. Final is the comparison used in the report.
Outputs go to results/. The script creates that folder.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.baseline import denoise_baseline, run_checks
from src.data import make_image, make_stress_image
from src.metrics import mean_ci, mse, objective, psnr
from src.modified import denoise_adaptive, run_adaptive_checks

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# Column order of results/metrics.csv. One row is one method on one image.
FIELDS = [
    "condition",
    "seed",
    "sigma",
    "method",
    "mse",
    "psnr",
    "runtime_s",
    "n_iter",
    "lam",
    "sigma_hat",
    "objective_u",
    "objective_f",
]


def load_config(path):
    """Read one JSON settings file. Paths in the file are not required."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def timed(function):
    """Call function once and return (value, seconds). Setup is not included."""
    start = time.perf_counter()
    value = function()
    return value, time.perf_counter() - start


def choose_alpha(cfg):
    """Pick alpha on validation images, or take the single configured value.

    The score is the mean MSE of the adaptive method over every validation
    seed and every noise level. The clean image is used only for that score.
    Test seeds are not read here.
    """
    alphas = [float(value) for value in cfg["alphas"]]
    if not cfg["select_alpha"]:
        print(f"alpha fixed by config: {alphas[0]}")
        return alphas[0]

    best_alpha = alphas[0]
    best_score = None
    for alpha in alphas:
        errors = []
        for seed in cfg["val_seeds"]:
            for sigma in cfg["sigmas"]:
                clean, noisy = make_image(seed, size=cfg["size"], sigma=sigma)
                restored, _, _ = denoise_adaptive(noisy, alpha, n_iter=cfg["n_iter"])
                errors.append(mse(restored, clean))
        score = float(np.mean(errors))
        print(f"validation alpha {alpha:6.1f}  mean MSE {score:.6f}")
        if best_score is None or score < best_score:
            best_score = score
            best_alpha = alpha
    print(f"chosen alpha {best_alpha}")
    return best_alpha


def score_pair(condition, seed, sigma, noisy, clean, fixed, adaptive, n_iter, fixed_lam, adaptive_lam, sigma_hat, fixed_time, adaptive_time):
    """Two CSV rows, fixed then adaptive, for one image."""
    rows = []
    for method, restored, lam, estimate, elapsed in (
        ("fixed", fixed, fixed_lam, "", fixed_time),
        ("adaptive", adaptive, adaptive_lam, sigma_hat, adaptive_time),
    ):
        rows.append({
            "condition": condition,
            "seed": seed,
            "sigma": sigma,
            "method": method,
            "mse": mse(restored, clean),
            "psnr": psnr(restored, clean),
            "runtime_s": elapsed,
            "n_iter": n_iter,
            "lam": lam,
            "sigma_hat": estimate,
            "objective_u": objective(restored, noisy, lam),
            "objective_f": objective(noisy, noisy, lam),
        })
    return rows


def run_image(condition, seed, sigma, clean, noisy, alpha, fixed_lam, n_iter):
    """Denoise one image with both methods. Timing covers the call only."""
    fixed, fixed_time = timed(
        lambda: denoise_baseline(noisy, fixed_lam, n_iter=n_iter)
    )
    (adaptive, adaptive_lam, sigma_hat), adaptive_time = timed(
        lambda: denoise_adaptive(noisy, alpha, n_iter=n_iter)
    )
    rows = score_pair(
        condition, seed, sigma, noisy, clean,
        fixed, adaptive, n_iter, fixed_lam, adaptive_lam, sigma_hat,
        fixed_time, adaptive_time,
    )
    return rows, fixed, adaptive


def collect(cfg, alpha, fixed_lam):
    """Test images, then stress images. Returns rows and the two example pictures."""
    n_iter = int(cfg["n_iter"])
    size = int(cfg["size"])
    rows = []
    example = None
    stress_picture = None
    example_sigma = float(cfg["sigmas"][-1])
    example_seed = int(cfg["test_seeds"][0])

    for sigma in cfg["sigmas"]:
        for seed in cfg["test_seeds"]:
            clean, noisy = make_image(int(seed), size=size, sigma=float(sigma))
            pair, fixed, adaptive = run_image(
                "standard", int(seed), float(sigma), clean, noisy,
                alpha, fixed_lam, n_iter,
            )
            rows.extend(pair)
            if int(seed) == example_seed and float(sigma) == example_sigma:
                example = {
                    "clean": clean, "noisy": noisy,
                    "fixed": fixed, "adaptive": adaptive,
                    "seed": example_seed, "sigma": example_sigma,
                }

    for seed in cfg["stress_seeds"]:
        clean, noisy = make_stress_image(
            int(seed), size=size, sigma=float(cfg["stress_sigma"])
        )
        pair, fixed, adaptive = run_image(
            "stress", int(seed), float(cfg["stress_sigma"]), clean, noisy,
            alpha, fixed_lam, n_iter,
        )
        rows.extend(pair)
        if stress_picture is None:
            stress_picture = {
                "clean": clean, "noisy": noisy,
                "fixed": fixed, "adaptive": adaptive,
                "seed": int(seed), "sigma": float(cfg["stress_sigma"]),
            }
    return rows, example, stress_picture


def write_metrics(path, rows):
    """Write one row per method per image. Numbers are not formatted away."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def summary_rows(rows):
    """Mean MSE, its interval, and the paired gap, per condition and sigma.

    The paired gap is adaptive MSE minus fixed MSE on the same image.
    A negative gap means the adaptive method has the smaller error.
    That gap is stored on the adaptive row only.
    """
    grouped = {}
    for row in rows:
        key = (row["condition"], row["sigma"], row["method"])
        grouped.setdefault(key, []).append(row)

    # Keep the order the images were run in: noise levels, then stress.
    order = []
    for row in rows:
        key = (row["condition"], row["sigma"])
        if key not in order:
            order.append(key)

    output = []
    for condition, sigma in order:
        fixed_rows = grouped[(condition, sigma, "fixed")]
        adaptive_rows = grouped[(condition, sigma, "adaptive")]
        fixed_by_seed = {item["seed"]: item["mse"] for item in fixed_rows}
        gaps = [
            item["mse"] - fixed_by_seed[item["seed"]]
            for item in adaptive_rows
        ]
        gap_mean, gap_low, gap_high = mean_ci(gaps)
        for method, block in (("fixed", fixed_rows), ("adaptive", adaptive_rows)):
            mse_mean, mse_low, mse_high = mean_ci([item["mse"] for item in block])
            psnr_mean, _, _ = mean_ci([item["psnr"] for item in block])
            runtime_mean, _, _ = mean_ci([item["runtime_s"] for item in block])
            on_adaptive = method == "adaptive"
            output.append({
                "condition": condition,
                "sigma": sigma,
                "method": method,
                "n": len(block),
                "mse_mean": mse_mean,
                "mse_low": mse_low,
                "mse_high": mse_high,
                "psnr_mean": psnr_mean,
                "runtime_mean_s": runtime_mean,
                "paired_mse_mean": gap_mean if on_adaptive else "",
                "paired_mse_low": gap_low if on_adaptive else "",
                "paired_mse_high": gap_high if on_adaptive else "",
            })
    return output


def write_summary(path, rows):
    """results/summary.csv. The paired columns sit on the adaptive row."""
    table = summary_rows(rows)
    fieldnames = list(table[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table)
    return table


def _show(axis, image, title, vmin, vmax):
    """One panel. Axes are pixel indices, not physical units."""
    axis.imshow(image, cmap="gray", vmin=vmin, vmax=vmax)
    axis.set_title(title)
    axis.set_xlabel("column")
    axis.set_ylabel("row")


def save_panels(path, picture, subtitle):
    """Clean, noisy, fixed, and adaptive, on one shared brightness scale."""
    panels = (
        (picture["clean"], "clean"),
        (picture["noisy"], "noisy"),
        (picture["fixed"], "fixed lambda"),
        (picture["adaptive"], "adaptive lambda"),
    )
    stack = [image for image, _ in panels]
    vmin = min(float(np.min(image)) for image in stack)
    vmax = max(float(np.max(image)) for image in stack)
    figure, axes = plt.subplots(2, 2, figsize=(8, 8))
    for axis, (image, title) in zip(axes.ravel(), panels):
        _show(axis, image, title, vmin, vmax)
    figure.suptitle(
        f"{subtitle}, seed {picture['seed']}, sigma {picture['sigma']}"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def save_comparison(path, table):
    """MSE against noise level on the standard images, with a 95% interval."""
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for method, marker in (("fixed", "o"), ("adaptive", "s")):
        block = [
            row for row in table
            if row["condition"] == "standard" and row["method"] == method
        ]
        block.sort(key=lambda row: row["sigma"])
        sigmas = [row["sigma"] for row in block]
        centre = [row["mse_mean"] for row in block]
        below = [row["mse_mean"] - row["mse_low"] for row in block]
        above = [row["mse_high"] - row["mse_mean"] for row in block]
        axis.errorbar(
            sigmas, centre, yerr=[below, above],
            marker=marker, capsize=4, label=method,
        )
    axis.set_xlabel("noise standard deviation")
    axis.set_ylabel("MSE (brightness squared)")
    axis.set_title("Test images. Bars are a 95% interval across images.")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def print_summary(table):
    """Short console view of the same numbers written to summary.csv."""
    print()
    print(f"{'condition':<10} {'sigma':>6} {'method':<10} {'n':>4} {'MSE':>10} {'95% low':>10} {'95% high':>10}")
    for row in table:
        print(
            f"{row['condition']:<10} {row['sigma']:6.2f} {row['method']:<10} {row['n']:4d}"
            f" {row['mse_mean']:10.5f} {row['mse_low']:10.5f} {row['mse_high']:10.5f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Compare fixed and adaptive TV denoising.")
    parser.add_argument("--config", required=True, help="Path to a JSON settings file.")
    args = parser.parse_args()
    config_path = Path(args.config)
    cfg = load_config(config_path)

    if cfg.get("run_checks", True):
        run_checks()
        run_adaptive_checks()

    # One untimed call so the first measured image is not paying for import warmup.
    denoise_baseline(np.zeros((16, 16)), lam=0.1, n_iter=5)

    alpha = choose_alpha(cfg)
    fixed_lam = alpha * float(cfg["fixed_sigma"]) ** 2
    print(f"fixed lambda = {fixed_lam:.6f}  (alpha * {cfg['fixed_sigma']}^2)")
    print(f"iterations = {cfg['n_iter']}, size = {cfg['size']}")

    rows, example, stress_picture = collect(cfg, alpha, fixed_lam)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_metrics(RESULTS / "metrics.csv", rows)
    table = write_summary(RESULTS / "summary.csv", rows)
    settings = {
        "config": str(config_path),
        "alpha": alpha,
        "fixed_lambda": fixed_lam,
        "fixed_sigma": cfg["fixed_sigma"],
        "n_iter": cfg["n_iter"],
        "size": cfg["size"],
        "select_alpha": cfg["select_alpha"],
        "val_seeds": cfg["val_seeds"],
        "test_seeds": cfg["test_seeds"],
        "stress_seeds": cfg["stress_seeds"],
    }
    with open(RESULTS / "settings_used.json", "w", encoding="utf-8") as handle:
        json.dump(settings, handle, indent=2)
        handle.write("\n")

    save_panels(RESULTS / "example.png", example, "standard image")
    save_comparison(RESULTS / "comparison.png", table)
    if stress_picture is not None:
        save_panels(RESULTS / "stress.png", stress_picture, "checkerboard stress")
    print_summary(table)
    print()
    print(f"wrote {RESULTS / 'metrics.csv'}")
    print(f"wrote {RESULTS / 'summary.csv'}")
    print(f"wrote {RESULTS / 'example.png'}")
    print(f"wrote {RESULTS / 'comparison.png'}")
    if stress_picture is not None:
        print(f"wrote {RESULTS / 'stress.png'}")


if __name__ == "__main__":
    main()
