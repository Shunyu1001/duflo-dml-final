"""
Local DML + IV for Duflo 2001.

Reads the data, builds the instrument and controls, runs normal IV,
then runs DML with cross fitting using sklearn.

Y = log hourly wage
D = years of education
Z = INPRES exposure instrument
X = district FE + cohort FE + cohort*ch71
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.getenv("DATA_PATH", "data/inpresdata.csv")
OUT_DIR = Path(os.getenv("OUT_DIR", "results"))
INSTRUMENT_SETS = [s.strip() for s in os.getenv("INSTRUMENT_SETS", "simple,age_specific").split(",") if s.strip()]
LEARNERS = [s.strip() for s in os.getenv("LEARNERS", "ridge,lasso,gbt,rf").split(",") if s.strip()]
K_FOLDS = int(os.getenv("K_FOLDS", "2"))
SEED = int(os.getenv("SEED", "123"))
USE_WEIGHTS = os.getenv("USE_WEIGHTS", "0") == "1"
SAVE_RESIDUALS = os.getenv("SAVE_RESIDUALS", "1") == "1"

@dataclass
class PreparedData:
    df: pd.DataFrame
    y: np.ndarray
    d: np.ndarray
    z: np.ndarray
    x: np.ndarray
    weights: np.ndarray | None
    z_names: list[str]
    sample_name: str

def safe_numeric(s: pd.Series) -> pd.Series:
    # to number, bad values become NaN
    return pd.to_numeric(s, errors="coerce")

def add_core_variables(df: pd.DataFrame) -> pd.DataFrame:
    # make the main variables
    df = df.copy()
    df["Y"] = safe_numeric(df["lhwage"])
    df["D"] = safe_numeric(df["yeduc"])
    df["birth_year"] = safe_numeric(df["p504thn"])
    df["age1974"] = 74.0 - df["birth_year"]
    df["region"] = safe_numeric(df["birthpl"])
    df["nin"] = safe_numeric(df["nin"])
    df["ch71"] = safe_numeric(df["ch71"])
    df["weight_clean"] = safe_numeric(df.get("weight", pd.Series(1.0, index=df.index))).fillna(1.0)

    # simple exposure: young in 1974 times program size
    df["young_2_6"] = df["age1974"].between(2, 6).astype(float)
    df["old_12_17"] = df["age1974"].between(12, 17).astype(float)
    df["z_simple"] = df["nin"] * df["young_2_6"]

    # one instrument per age
    for age in range(2, 13):
        df[f"z_age_{age}"] = df["nin"] * (df["age1974"] == age).astype(float)
    return df

def choose_sample_and_instruments(df: pd.DataFrame, instrument_set: str) -> tuple[pd.DataFrame, list[str], str]:
    # pick the sample and the instrument columns
    # simple: young vs old, one instrument
    # age_specific: one instrument per age, ages 13-24 are the control group
    if instrument_set == "simple":
        keep = df["age1974"].between(2, 6) | df["age1974"].between(12, 17)
        return df.loc[keep].copy(), ["z_simple"], "ages 2--6 vs 12--17"
    if instrument_set == "age_specific":
        keep = df["age1974"].between(2, 24)
        z_cols = [f"z_age_{age}" for age in range(2, 13)]
        return df.loc[keep].copy(), z_cols, "ages 2--12 instruments, ages 13--24 controls"
    raise ValueError(f"Unknown instrument_set={instrument_set!r}")

def build_controls(df: pd.DataFrame) -> pd.DataFrame:
    # controls X: district FE, cohort FE, cohort times ch71
    # ch71 is standardized first to keep the numbers stable
    base = df[["region", "birth_year", "ch71"]].copy()
    base["region"] = base["region"].astype("Int64").astype(str)
    base["birth_year"] = base["birth_year"].astype("Int64").astype(str)

    region_fe = pd.get_dummies(base["region"], prefix="region", drop_first=True, dtype=float)
    cohort_fe = pd.get_dummies(base["birth_year"], prefix="cohort", drop_first=True, dtype=float)

    ch = base["ch71"].astype(float)
    ch_std = (ch - ch.mean()) / ch.std(ddof=0)
    interaction_cols = {}
    cohorts = sorted(base["birth_year"].dropna().unique())
    for cohort in cohorts[1:]:
        interaction_cols[f"cohort_{cohort}_x_ch71"] = (base["birth_year"] == cohort).astype(float) * ch_std
    interactions = pd.DataFrame(interaction_cols, index=df.index)

    X = pd.concat([region_fe, cohort_fe, interactions], axis=1).astype(float)
    X.insert(0, "const", 1.0)
    return X

def prepare_data(raw: pd.DataFrame, instrument_set: str) -> PreparedData:
    # build Y, D, Z, X for one instrument set
    df = add_core_variables(raw)
    sample, z_cols, sample_name = choose_sample_and_instruments(df, instrument_set)
    needed = ["Y", "D", "region", "birth_year", "ch71", "nin", "weight_clean"] + z_cols
    sample = sample.dropna(subset=needed).copy()

    X = build_controls(sample)
    y = sample["Y"].to_numpy(float)
    d = sample["D"].to_numpy(float)
    z = sample[z_cols].to_numpy(float)
    weights = sample["weight_clean"].to_numpy(float) if USE_WEIGHTS else None
    return PreparedData(sample, y, d, z, X.to_numpy(float), weights, z_cols, sample_name)

def weighted_crossprod(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    if w is None:
        return a.T @ b
    return a.T @ (b * w[:, None] if b.ndim == 2 else b * w)

def weighted_lstsq(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    # weighted least squares with normal equations
    # small ridge term just so the solve does not break
    if w is None:
        Xw = X
        yw = y
    else:
        sw = np.sqrt(w / np.mean(w))
        Xw = X * sw[:, None]
        yw = y * sw
    XtX = Xw.T @ Xw
    Xty = Xw.T @ yw
    ridge = 1e-8 * np.eye(XtX.shape[0])
    try:
        return np.linalg.solve(XtX + ridge, Xty)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(XtX + ridge) @ Xty

def residualize_targets(targets: np.ndarray, X: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    # residualize many targets on the same X in one solve
    T = np.atleast_2d(targets)
    if T.shape[0] != X.shape[0]:
        T = T.T
    if w is None:
        Xw = X
        Tw = T
    else:
        sw = np.sqrt(w / np.mean(w))
        Xw = X * sw[:, None]
        Tw = T * sw[:, None]
    XtX = Xw.T @ Xw
    XtT = Xw.T @ Tw
    ridge = 1e-8 * np.eye(XtX.shape[0])
    try:
        B = np.linalg.solve(XtX + ridge, XtT)
    except np.linalg.LinAlgError:
        B = np.linalg.pinv(XtX + ridge) @ XtT
    R = T - X @ B
    return R

def residualize_linear(target: np.ndarray, X: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    # residualize one target on X
    beta = weighted_lstsq(X, target, w)
    return target - X @ beta

def residualize_matrix(Z: np.ndarray, X: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    # residualize every column of Z on X
    return residualize_targets(Z, X, w)

def ols_coef(y: np.ndarray, X: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    return weighted_lstsq(X, y, w)

def first_stage_f(d_tilde: np.ndarray, z_tilde: np.ndarray, w: np.ndarray | None = None) -> float:
    # first stage F for the instruments
    z = np.atleast_2d(z_tilde)
    if z.shape[0] != d_tilde.shape[0]:
        z = z.T
    q = z.shape[1]
    if w is None:
        d0 = d_tilde - d_tilde.mean()
        rss0 = float(d0 @ d0)
        beta = np.linalg.lstsq(z, d_tilde, rcond=None)[0]
        resid = d_tilde - z @ beta
        rss1 = float(resid @ resid)
    else:
        wm = w / np.mean(w)
        d0 = d_tilde - np.average(d_tilde, weights=wm)
        rss0 = float(np.sum(wm * d0**2))
        beta = weighted_lstsq(z, d_tilde, wm)
        resid = d_tilde - z @ beta
        rss1 = float(np.sum(wm * resid**2))
    n = len(d_tilde)
    return ((rss0 - rss1) / q) / (rss1 / max(n - q, 1))

def iv_from_residuals(y_tilde: np.ndarray, d_tilde: np.ndarray, z_tilde: np.ndarray, w: np.ndarray | None = None) -> float:
    # 2SLS on the residuals
    Z = np.atleast_2d(z_tilde)
    if Z.shape[0] != len(y_tilde):
        Z = Z.T
    if w is None:
        ZZ = Z.T @ Z
        Zy = Z.T @ y_tilde
        Zd = Z.T @ d_tilde
        return float((Zd.T @ np.linalg.solve(ZZ, Zy)) / (Zd.T @ np.linalg.solve(ZZ, Zd)))
    sw = np.sqrt(w / np.mean(w))
    Zw = Z * sw[:, None]
    yw = y_tilde * sw
    dw = d_tilde * sw
    ZZ = Zw.T @ Zw
    Zy = Zw.T @ yw
    Zd = Zw.T @ dw
    return float((Zd.T @ np.linalg.solve(ZZ, Zy)) / (Zd.T @ np.linalg.solve(ZZ, Zd)))

def classical_did_iv(data: PreparedData) -> dict[str, float | str | int]:
    # normal Duflo layer: first stage, reduced form, IV
    all_resid = residualize_targets(np.column_stack([data.y, data.d, data.z]), data.x, data.weights)
    y_tilde = all_resid[:, 0]
    d_tilde = all_resid[:, 1]
    z_tilde = all_resid[:, 2:]

    fs_beta = ols_coef(d_tilde, z_tilde, data.weights)
    rf_beta = ols_coef(y_tilde, z_tilde, data.weights)
    theta = iv_from_residuals(y_tilde, d_tilde, z_tilde, data.weights)
    fstat = first_stage_f(d_tilde, z_tilde, data.weights)

    out = {
        "layer": "classical",
        "learner": "linear_controls",
        "n": len(data.y),
        "q_instruments": data.z.shape[1],
        "sample": data.sample_name,
        "first_stage_F": fstat,
        "theta_iv": theta,
    }
    if data.z.shape[1] == 1:
        out["first_stage_pi"] = float(fs_beta[0])
        out["reduced_form_rho"] = float(rf_beta[0])
        out["wald_rho_over_pi"] = float(rf_beta[0] / fs_beta[0])
    else:
        out["first_stage_pi"] = np.nan
        out["reduced_form_rho"] = np.nan
        out["wald_rho_over_pi"] = np.nan
    return out

def make_learner(name: str):
    # pick the ML model for the nuisance step
    name = name.lower()
    if name == "ridge":
        return "fast_ridge"
    if name == "lasso":
        return Pipeline([("scale", StandardScaler()), ("model", Lasso(alpha=0.001, max_iter=20000))])
    if name == "gbt":
        return GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=SEED)
    if name == "rf":
        return RandomForestRegressor(n_estimators=120, max_depth=8, min_samples_leaf=20, n_jobs=-1, random_state=SEED)
    raise ValueError(f"Unknown learner={name!r}")

def fast_ridge_predict(X_train, y_train, X_test, w_train=None, alpha: float = 1.0):
    # fast ridge with normal equations, intercept is not penalized
    Xtr = np.column_stack([np.ones(X_train.shape[0]), X_train])
    Xte = np.column_stack([np.ones(X_test.shape[0]), X_test])
    if w_train is None:
        Xw = Xtr
        yw = y_train
    else:
        sw = np.sqrt(w_train / np.mean(w_train))
        Xw = Xtr * sw[:, None]
        yw = y_train * sw
    XtX = Xw.T @ Xw
    penalty = alpha * np.eye(XtX.shape[0])
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(XtX + penalty, Xw.T @ yw)
    return Xte @ beta

def fast_ridge_predict_multi(X_train, Y_train, X_test, w_train=None, alpha: float = 1.0):
    # same ridge but for many targets at once
    Xtr = np.column_stack([np.ones(X_train.shape[0]), X_train])
    Xte = np.column_stack([np.ones(X_test.shape[0]), X_test])
    if w_train is None:
        Xw = Xtr
        Yw = Y_train
    else:
        sw = np.sqrt(w_train / np.mean(w_train))
        Xw = Xtr * sw[:, None]
        Yw = Y_train * sw[:, None]
    XtX = Xw.T @ Xw
    penalty = alpha * np.eye(XtX.shape[0])
    penalty[0, 0] = 0.0
    B = np.linalg.solve(XtX + penalty, Xw.T @ Yw)
    return Xte @ B

def fit_predict(model, X_train, y_train, X_test, w_train=None):
    # fit then predict, use weights if the model takes them
    if model == "fast_ridge":
        return fast_ridge_predict(X_train, y_train, X_test, w_train=w_train, alpha=1.0)
    fitted = clone(model)
    if w_train is not None:
        try:
            fitted.fit(X_train, y_train, sample_weight=w_train)
        except ValueError:
            fitted.fit(X_train, y_train, model__sample_weight=w_train)
        except TypeError:
            fitted.fit(X_train, y_train)
    else:
        fitted.fit(X_train, y_train)
    return fitted.predict(X_test)

def dml_pliv(data: PreparedData, learner_name: str) -> tuple[dict[str, float | str | int], pd.DataFrame]:
    # DML with cross fitting, predict Y, D, Z out of fold
    X = data.x[:, 1:]  # drop the constant, the models add their own
    y, d, Z = data.y, data.d, data.z
    n, q = Z.shape
    y_hat = np.zeros(n)
    d_hat = np.zeros(n)
    z_hat = np.zeros((n, q))
    folds = np.zeros(n, dtype=int)

    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    base = make_learner(learner_name)

    for k, (train_idx, test_idx) in enumerate(kf.split(X)):
        folds[test_idx] = k
        w_train = data.weights[train_idx] if data.weights is not None else None
        if base == "fast_ridge":
            targets_train = np.column_stack([y[train_idx], d[train_idx], Z[train_idx, :]])
            preds = fast_ridge_predict_multi(X[train_idx], targets_train, X[test_idx], w_train=w_train, alpha=1.0)
            y_hat[test_idx] = preds[:, 0]
            d_hat[test_idx] = preds[:, 1]
            z_hat[test_idx, :] = preds[:, 2:]
        else:
            y_hat[test_idx] = fit_predict(base, X[train_idx], y[train_idx], X[test_idx], w_train)
            d_hat[test_idx] = fit_predict(base, X[train_idx], d[train_idx], X[test_idx], w_train)
            for j in range(q):
                z_hat[test_idx, j] = fit_predict(base, X[train_idx], Z[train_idx, j], X[test_idx], w_train)

    y_tilde = y - y_hat
    d_tilde = d - d_hat
    z_tilde = Z - z_hat

    fs_beta = ols_coef(d_tilde, z_tilde, data.weights)
    rf_beta = ols_coef(y_tilde, z_tilde, data.weights)
    theta = iv_from_residuals(y_tilde, d_tilde, z_tilde, data.weights)
    fstat = first_stage_f(d_tilde, z_tilde, data.weights)

    out = {
        "layer": "dml",
        "learner": learner_name,
        "n": n,
        "q_instruments": q,
        "sample": data.sample_name,
        "first_stage_F": fstat,
        "theta_iv": theta,
    }
    if q == 1:
        out["first_stage_pi"] = float(fs_beta[0])
        out["reduced_form_rho"] = float(rf_beta[0])
        out["wald_rho_over_pi"] = float(rf_beta[0] / fs_beta[0])
    else:
        out["first_stage_pi"] = np.nan
        out["reduced_form_rho"] = np.nan
        out["wald_rho_over_pi"] = np.nan

    residuals = pd.DataFrame({
        "fold": folds,
        "y": y,
        "d": d,
        "y_hat": y_hat,
        "d_hat": d_hat,
        "y_tilde": y_tilde,
        "d_tilde": d_tilde,
    })
    for j, name in enumerate(data.z_names):
        residuals[name] = Z[:, j]
        residuals[f"{name}_hat"] = z_hat[:, j]
        residuals[f"{name}_tilde"] = z_tilde[:, j]
    return out, residuals


def save_ml_comparison(results: pd.DataFrame, out_dir: Path) -> None:
    # table and plot of the DML estimate across ML methods
    dml = results.loc[results["layer"] == "dml"].copy()
    if dml.empty:
        return
    columns = [
        "instrument_set",
        "learner",
        "theta_iv",
        "first_stage_F",
        "first_stage_pi",
        "reduced_form_rho",
        "wald_rho_over_pi",
        "n",
        "q_instruments",
        "sample",
    ]
    dml = dml[[c for c in columns if c in dml.columns]].sort_values(["instrument_set", "learner"])
    dml.to_csv(out_dir / "dml_ml_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    dml["label"] = dml["instrument_set"].astype(str) + " / " + dml["learner"].astype(str)
    ax.barh(dml["label"], dml["theta_iv"].astype(float))
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(r"$\hat\theta_{DML-IV}$")
    ax.set_title("DML-IV estimates under different ML nuisance learners")
    fig.tight_layout()
    fig.savefig(out_dir / "dml_ml_comparison.png", dpi=200)
    plt.close(fig)

def plot_results(results: pd.DataFrame, out_dir: Path) -> None:
    # plot the classical and DML estimates together
    fig, ax = plt.subplots(figsize=(9, 4.5))
    tmp = results.copy()
    tmp["label"] = tmp["instrument_set"] + " / " + tmp["layer"] + " / " + tmp["learner"]
    ax.barh(tmp["label"], tmp["theta_iv"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Return to schooling: IV coefficient on years of education")
    ax.set_title("Duflo (2001) classical IV and DML-PLIV estimates")
    fig.tight_layout()
    fig.savefig(out_dir / "iv_estimates.png", dpi=200)
    plt.close(fig)

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA_PATH)
    rows = []

    for instrument_set in INSTRUMENT_SETS:
        data = prepare_data(raw, instrument_set)
        classical = classical_did_iv(data)
        classical["instrument_set"] = instrument_set
        rows.append(classical)

        for learner in LEARNERS:
            dml, residuals = dml_pliv(data, learner)
            dml["instrument_set"] = instrument_set
            rows.append(dml)
            if SAVE_RESIDUALS:
                residuals.to_csv(OUT_DIR / f"residuals_{instrument_set}_{learner}.csv", index=False)

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "main_results.csv", index=False)
    save_ml_comparison(results, OUT_DIR)
    plot_results(results, OUT_DIR)
    print(results.to_string(index=False))
    print(f"\nSaved results to {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
