"""
Bootstrap the DML-IV estimate with numba.

The DML scripts save residual files like results/residuals_simple_ridge.csv.
With one instrument the estimate is
    theta = sum(Z_tilde * Y_tilde) / sum(Z_tilde * D_tilde).
This script resamples the rows many times and recomputes theta to get a
standard error. If numba is there the loop is JIT compiled, if not it falls
back to numpy.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESIDUAL_GLOB = os.getenv("RESIDUAL_GLOB", "results/residuals_simple_*.csv")
OUT_DIR = Path(os.getenv("OUT_DIR", "results"))
BOOT_REPS = int(os.getenv("BOOT_REPS", "500"))
SEED = int(os.getenv("SEED", "2026"))

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False

    def njit(func=None, **_kwargs):
        return func if func is not None else (lambda f: f)

@njit
def bootstrap_theta_numba(y_tilde: np.ndarray, d_tilde: np.ndarray, z_tilde: np.ndarray, reps: int, seed: int) -> np.ndarray:
    # bootstrap loop, compiled by numba
    np.random.seed(seed)
    n = y_tilde.shape[0]
    draws = np.empty(reps)
    for b in range(reps):
        numerator = 0.0
        denominator = 0.0
        for _ in range(n):
            j = np.random.randint(0, n)
            numerator += z_tilde[j] * y_tilde[j]
            denominator += z_tilde[j] * d_tilde[j]
        draws[b] = numerator / denominator
    return draws

def bootstrap_theta_numpy(y_tilde: np.ndarray, d_tilde: np.ndarray, z_tilde: np.ndarray, reps: int, seed: int) -> np.ndarray:
    # same thing in plain numpy
    rng = np.random.default_rng(seed)
    n = len(y_tilde)
    draws = np.empty(reps)
    for b in range(reps):
        idx = rng.integers(0, n, size=n)
        numerator = np.sum(z_tilde[idx] * y_tilde[idx])
        denominator = np.sum(z_tilde[idx] * d_tilde[idx])
        draws[b] = numerator / denominator
    return draws

def find_single_instrument_tilde_column(df: pd.DataFrame) -> str:
    # find the one residualized instrument column
    candidates = [c for c in df.columns if c.startswith("z_") and c.endswith("_tilde")]
    if len(candidates) != 1:
        raise ValueError(
            "Numba bootstrap currently expects exactly one residualized instrument column. "
            f"Found {len(candidates)} candidates: {candidates}. Use the simple instrument residual file."
        )
    return candidates[0]

def estimate_original(y_tilde: np.ndarray, d_tilde: np.ndarray, z_tilde: np.ndarray) -> dict[str, float]:
    # the estimate on the original residuals
    zz = float(np.sum(z_tilde * z_tilde))
    zd = float(np.sum(z_tilde * d_tilde))
    zy = float(np.sum(z_tilde * y_tilde))
    pi = zd / zz
    rho = zy / zz
    theta = zy / zd
    resid = d_tilde - pi * z_tilde
    rss1 = float(np.sum(resid**2))
    rss0 = float(np.sum((d_tilde - d_tilde.mean()) ** 2))
    n = len(y_tilde)
    first_stage_f = ((rss0 - rss1) / 1.0) / (rss1 / max(n - 1, 1))
    return {"theta": theta, "pi": pi, "rho": rho, "first_stage_F": first_stage_f, "n": n}

def summarize_draws(path: str, draws: np.ndarray, original: dict[str, float]) -> dict[str, float | str | int]:
    # one row summary of the bootstrap
    return {
        "residual_file": Path(path).name,
        "backend": "numba" if NUMBA_AVAILABLE else "numpy_fallback",
        "reps": int(len(draws)),
        "n": int(original["n"]),
        "theta_original": original["theta"],
        "theta_boot_mean": float(np.mean(draws)),
        "theta_boot_sd": float(np.std(draws, ddof=1)),
        "theta_ci_025": float(np.quantile(draws, 0.025)),
        "theta_ci_975": float(np.quantile(draws, 0.975)),
        "first_stage_pi": original["pi"],
        "reduced_form_rho": original["rho"],
        "first_stage_F": original["first_stage_F"],
    }

def plot_bootstrap(draws_by_file: dict[str, np.ndarray], out_dir: Path) -> None:
    # histogram of the draws for each file
    for name, draws in draws_by_file.items():
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.hist(draws, bins=40, alpha=0.85)
        ax.axvline(np.mean(draws), color="black", linewidth=1.2)
        ax.set_title(f"Bootstrap distribution: {name}")
        ax.set_xlabel("DML-IV estimate")
        ax.set_ylabel("count")
        fig.tight_layout()
        safe = name.replace(".csv", "").replace("/", "_")
        fig.savefig(out_dir / f"bootstrap_{safe}.png", dpi=200)
        plt.close(fig)

def process_file(path: str) -> tuple[dict, np.ndarray]:
    # load one residual file and bootstrap it
    df = pd.read_csv(path)
    z_col = find_single_instrument_tilde_column(df)
    y_tilde = df["y_tilde"].to_numpy(float)
    d_tilde = df["d_tilde"].to_numpy(float)
    z_tilde = df[z_col].to_numpy(float)
    mask = np.isfinite(y_tilde) & np.isfinite(d_tilde) & np.isfinite(z_tilde)
    y_tilde = y_tilde[mask]
    d_tilde = d_tilde[mask]
    z_tilde = z_tilde[mask]
    original = estimate_original(y_tilde, d_tilde, z_tilde)
    if NUMBA_AVAILABLE:
        draws = bootstrap_theta_numba(y_tilde, d_tilde, z_tilde, BOOT_REPS, SEED)
    else:
        draws = bootstrap_theta_numpy(y_tilde, d_tilde, z_tilde, BOOT_REPS, SEED)
    return summarize_draws(path, draws, original), draws

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(RESIDUAL_GLOB))
    if not files:
        raise FileNotFoundError(f"No residual files matched {RESIDUAL_GLOB!r}. Run run_local.py first.")
    rows = []
    draws_by_file = {}
    for path in files:
        print(f"Bootstrapping {path}")
        summary, draws = process_file(path)
        rows.append(summary)
        draws_by_file[Path(path).name] = draws
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(OUT_DIR / "bootstrap_summary.csv", index=False)
    plot_bootstrap(draws_by_file, OUT_DIR)
    print(summary_df.to_string(index=False))
    print(f"\nSaved bootstrap outputs to {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
