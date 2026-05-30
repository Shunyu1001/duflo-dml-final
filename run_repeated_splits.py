"""
Run DML many times with different fold seeds to check if the estimate is stable.

This is not a simulation. It uses the real data every time, only the random
fold split changes. Each run is one (instrument_set, learner, seed) and the runs
do not talk to each other, so we run them in parallel with ProcessPoolExecutor.

Example:
    N_WORKERS=4 \
    SEEDS=101,102,103,104,105 \
    INSTRUMENT_SETS=simple,age_specific \
    LEARNERS=ridge,lasso \
    K_FOLDS=5 \
    python run_repeated_splits.py
"""
from __future__ import annotations
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
DATA_PATH = os.getenv("DATA_PATH", "data/inpresdata.csv")
OUT_DIR = Path(os.getenv("OUT_DIR", "results"))
INSTRUMENT_SETS = [s.strip() for s in os.getenv("INSTRUMENT_SETS", "simple,age_specific").split(",") if s.strip()]
LEARNERS = [s.strip() for s in os.getenv("LEARNERS", "ridge").split(",") if s.strip()]
SEEDS = [int(s.strip()) for s in os.getenv("SEEDS", "101,102,103,104,105").split(",") if s.strip()]
K_FOLDS = int(os.getenv("K_FOLDS", "5"))
USE_WEIGHTS = os.getenv("USE_WEIGHTS", "0") == "1"
N_WORKERS = int(os.getenv("N_WORKERS", "1"))

@dataclass(frozen=True)
class Experiment:
    # one run in the parallel grid
    instrument_set: str
    learner: str
    seed: int


def experiment_grid() -> list[Experiment]:
    # all combinations of instrument, learner and seed
    return [
        Experiment(instrument_set=inst, learner=learner, seed=seed)
        for inst in INSTRUMENT_SETS
        for learner in LEARNERS
        for seed in SEEDS
    ]


def run_one_experiment(exp: Experiment) -> dict:
    # one DML run, imported inside the worker so each process is clean
    import run_local as core

    core.SEED = exp.seed
    core.K_FOLDS = K_FOLDS
    core.USE_WEIGHTS = USE_WEIGHTS
    core.SAVE_RESIDUALS = False

    started = perf_counter()
    raw = pd.read_csv(DATA_PATH)
    data = core.prepare_data(raw, exp.instrument_set)
    result, _ = core.dml_pliv(data, exp.learner)
    elapsed = perf_counter() - started
    result.update(
        {
            "instrument_set": exp.instrument_set,
            "learner": exp.learner,
            "seed": exp.seed,
            "k_folds": K_FOLDS,
            "use_weights": int(USE_WEIGHTS),
            "seconds": elapsed,
            "worker_pid": os.getpid(),
        }
    )
    return result


def run_grid_parallel(grid: list[Experiment]) -> list[dict]:
    # run the grid in one process or in many
    if N_WORKERS <= 1 or len(grid) <= 1:
        rows = []
        for exp in grid:
            print(f"Running instrument={exp.instrument_set}, learner={exp.learner}, seed={exp.seed}")
            rows.append(run_one_experiment(exp))
        return rows

    rows = []
    print(f"Running {len(grid)} experiments with {N_WORKERS} worker processes")
    with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
        futures = {executor.submit(run_one_experiment, exp): exp for exp in grid}
        for future in as_completed(futures):
            exp = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                print(f"FAILED instrument={exp.instrument_set}, learner={exp.learner}, seed={exp.seed}: {exc}")
                raise
            rows.append(row)
            print(
                "Finished "
                f"instrument={exp.instrument_set}, learner={exp.learner}, seed={exp.seed}, "
                f"theta={row.get('theta_iv', float('nan')):.6f}, seconds={row.get('seconds', 0.0):.2f}"
            )
    return rows


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    # mean, median and sd of the estimate across runs
    rows = []
    for (inst, learner), group in results.groupby(["instrument_set", "learner"]):
        theta = group["theta_iv"].astype(float)
        fstat = group["first_stage_F"].astype(float)
        rows.append(
            {
                "instrument_set": inst,
                "learner": learner,
                "runs": len(group),
                "theta_mean": theta.mean(),
                "theta_median": theta.median(),
                "theta_sd": theta.std(ddof=1) if len(theta) > 1 else 0.0,
                "theta_min": theta.min(),
                "theta_max": theta.max(),
                "theta_q25": theta.quantile(0.25),
                "theta_q75": theta.quantile(0.75),
                "first_stage_F_mean": fstat.mean(),
                "first_stage_F_min": fstat.min(),
                "seconds_total": group["seconds"].sum(),
                "workers_used": group["worker_pid"].nunique() if "worker_pid" in group else 1,
            }
        )
    return pd.DataFrame(rows)


def plot_stability(results: pd.DataFrame, out_dir: Path) -> None:
    # one plot showing the spread of estimates
    if results.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = []
    positions = []
    pos = 0
    for (inst, learner), group in results.groupby(["instrument_set", "learner"]):
        y = group["theta_iv"].astype(float).to_numpy()
        x = np.full_like(y, pos, dtype=float)
        ax.scatter(x, y, alpha=0.75)
        med = np.median(y)
        ax.plot([pos - 0.25, pos + 0.25], [med, med], linewidth=2)
        labels.append(f"{inst}\n{learner}")
        positions.append(pos)
        pos += 1
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("DML-IV estimate across random folds")
    ax.set_title("Parallel repeated cross-fitting stability check")
    fig.tight_layout()
    fig.savefig(out_dir / "repeated_splits_stability.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grid = experiment_grid()
    rows = run_grid_parallel(grid)
    results = pd.DataFrame(rows).sort_values(["instrument_set", "learner", "seed"])
    summary = summarize(results)
    results.to_csv(OUT_DIR / "repeated_splits.csv", index=False)
    summary.to_csv(OUT_DIR / "repeated_splits_summary.csv", index=False)
    plot_stability(results, OUT_DIR)

    display_cols = ["instrument_set", "learner", "seed", "theta_iv", "first_stage_F", "seconds", "worker_pid"]
    print("\nRepeated split estimates:")
    print(results[display_cols].to_string(index=False))
    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nSaved repeated split outputs to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
