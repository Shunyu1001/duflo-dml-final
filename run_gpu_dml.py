"""
Optional GPU version of DML with RAPIDS/cuML.

The slow part of DML is fitting the nuisance models for E[Y|X], E[D|X], E[Z|X]
in each fold. This script does that on a GPU when cuML is there. Run it on a
GPU machine. If cuML is missing, use run_local.py or run_spark_aws.py instead.

Example:
    GPU_LEARNERS=ridge,lasso,rf INSTRUMENT_SETS=simple K_FOLDS=5 \
    python run_gpu_dml.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import run_local as core

DATA_PATH = os.getenv("DATA_PATH", "data/inpresdata.csv")
OUT_DIR = Path(os.getenv("OUT_DIR", "results"))
INSTRUMENT_SETS = [s.strip() for s in os.getenv("INSTRUMENT_SETS", "simple").split(",") if s.strip()]
GPU_LEARNERS = [s.strip() for s in os.getenv("GPU_LEARNERS", "ridge,lasso").split(",") if s.strip()]
K_FOLDS = int(os.getenv("K_FOLDS", "5"))
SEED = int(os.getenv("SEED", "123"))
SAVE_RESIDUALS = os.getenv("SAVE_RESIDUALS", "1") == "1"


def load_rapids():
    # import RAPIDS only when needed so the rest of the project runs without a GPU
    try:
        import cupy as cp  # type: ignore
        from cuml.linear_model import Ridge as CuRidge  # type: ignore
        from cuml.linear_model import Lasso as CuLasso  # type: ignore
        from cuml.ensemble import RandomForestRegressor as CuRF  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "RAPIDS/cuML is not available. Run this script on a GPU machine with RAPIDS, "
            "or use run_local.py / run_spark_aws.py instead."
        ) from exc
    return cp, CuRidge, CuLasso, CuRF


def make_gpu_model(name: str, CuRidge, CuLasso, CuRF):
    # pick a cuML model
    name = name.lower()
    if name == "ridge":
        return CuRidge(alpha=1.0, fit_intercept=True)
    if name == "lasso":
        return CuLasso(alpha=0.001, fit_intercept=True, max_iter=2000)
    if name == "rf":
        return CuRF(n_estimators=120, max_depth=8, random_state=SEED)
    raise ValueError(f"Unknown GPU learner={name!r}; use ridge, lasso, or rf.")


def as_numpy(cp, x) -> np.ndarray:
    # turn a cupy/cuml object back into a numpy array
    try:
        return cp.asnumpy(x)
    except Exception:
        try:
            return x.to_numpy()
        except Exception:
            return np.asarray(x)


def fit_predict_gpu(cp, model, X_train, y_train, X_test) -> np.ndarray:
    # fit one cuML model, return cpu predictions
    Xg = cp.asarray(X_train, dtype=cp.float32)
    yg = cp.asarray(y_train, dtype=cp.float32)
    Xtg = cp.asarray(X_test, dtype=cp.float32)
    model.fit(Xg, yg)
    pred = model.predict(Xtg)
    return as_numpy(cp, pred).reshape(-1)


def gpu_dml_pliv(data: core.PreparedData, learner: str, cp, CuRidge, CuLasso, CuRF) -> tuple[dict, pd.DataFrame]:
    # DML with cross fitting, nuisance models trained by cuML
    X = data.x[:, 1:].astype(np.float32)  # drop the constant, cuML adds its own
    y = data.y.astype(np.float32)
    d = data.d.astype(np.float32)
    Z = data.z.astype(np.float32)
    n, q = Z.shape
    y_hat = np.zeros(n)
    d_hat = np.zeros(n)
    z_hat = np.zeros((n, q))
    folds = np.zeros(n, dtype=int)
    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)

    for k, (train_idx, test_idx) in enumerate(kf.split(X)):
        folds[test_idx] = k
        y_hat[test_idx] = fit_predict_gpu(cp, make_gpu_model(learner, CuRidge, CuLasso, CuRF), X[train_idx], y[train_idx], X[test_idx])
        d_hat[test_idx] = fit_predict_gpu(cp, make_gpu_model(learner, CuRidge, CuLasso, CuRF), X[train_idx], d[train_idx], X[test_idx])
        for j in range(q):
            z_hat[test_idx, j] = fit_predict_gpu(cp, make_gpu_model(learner, CuRidge, CuLasso, CuRF), X[train_idx], Z[train_idx, j], X[test_idx])

    y_tilde = data.y - y_hat
    d_tilde = data.d - d_hat
    z_tilde = data.z - z_hat
    fs_beta = core.ols_coef(d_tilde, z_tilde, None)
    rf_beta = core.ols_coef(y_tilde, z_tilde, None)
    theta = core.iv_from_residuals(y_tilde, d_tilde, z_tilde, None)
    fstat = core.first_stage_f(d_tilde, z_tilde, None)

    result = {
        "layer": "gpu_dml",
        "learner": learner,
        "n": n,
        "q_instruments": q,
        "sample": data.sample_name,
        "first_stage_F": fstat,
        "theta_iv": theta,
    }
    if q == 1:
        result.update({"first_stage_pi": float(fs_beta[0]), "reduced_form_rho": float(rf_beta[0]), "wald_rho_over_pi": float(rf_beta[0] / fs_beta[0])})
    else:
        result.update({"first_stage_pi": np.nan, "reduced_form_rho": np.nan, "wald_rho_over_pi": np.nan})

    residuals = pd.DataFrame({"fold": folds, "y_tilde": y_tilde, "d_tilde": d_tilde})
    for j, name in enumerate(data.z_names):
        residuals[f"{name}_tilde"] = z_tilde[:, j]
    return result, residuals


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cp, CuRidge, CuLasso, CuRF = load_rapids()
    core.USE_WEIGHTS = False  # keep the GPU run unweighted, cuML weight support varies
    raw = pd.read_csv(DATA_PATH)
    rows = []
    for instrument_set in INSTRUMENT_SETS:
        data = core.prepare_data(raw, instrument_set)
        for learner in GPU_LEARNERS:
            result, residuals = gpu_dml_pliv(data, learner, cp, CuRidge, CuLasso, CuRF)
            result["instrument_set"] = instrument_set
            rows.append(result)
            if SAVE_RESIDUALS:
                residuals.to_csv(OUT_DIR / f"gpu_residuals_{instrument_set}_{learner}.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "gpu_dml_results.csv", index=False)
    print(out.to_string(index=False))
    print(f"Saved GPU DML results to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
