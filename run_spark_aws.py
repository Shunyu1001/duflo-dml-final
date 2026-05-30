"""
PySpark version for AWS EMR.

Same DML + IV as the local script but in Spark so it runs on a cluster.
Run it with spark-submit. It can read and write local paths or s3 paths.

Env vars:
    INPUT_PATH       path to inpresdata.csv
    OUTPUT_PATH      output folder
    INSTRUMENT_SETS  simple,age_specific
    LEARNERS         ridge,lasso,gbt,rf
    K_FOLDS          number of folds
    SAVE_RESIDUALS   1 or 0
"""

from __future__ import annotations

import os
from functools import reduce

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

INPUT_PATH = os.getenv("INPUT_PATH", "data/inpresdata.csv")
OUTPUT_PATH = os.getenv("OUTPUT_PATH", "results_spark")
INSTRUMENT_SETS = [s.strip() for s in os.getenv("INSTRUMENT_SETS", "simple,age_specific").split(",") if s.strip()]
LEARNERS = [s.strip() for s in os.getenv("LEARNERS", "ridge,lasso,gbt,rf").split(",") if s.strip()]
K_FOLDS = int(os.getenv("K_FOLDS", "5"))
SEED = int(os.getenv("SEED", "123"))
SAVE_RESIDUALS = os.getenv("SAVE_RESIDUALS", "1") == "1"

def spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("duflo-dml-did-iv")
        .getOrCreate()
    )

def add_core_variables(df: DataFrame) -> DataFrame:
    # make Y, D, age, exposure and instruments in spark
    df = df.withColumn("row_id", F.monotonically_increasing_id())
    df = df.withColumn("Y", F.col("lhwage").cast("double"))
    df = df.withColumn("D", F.col("yeduc").cast("double"))
    df = df.withColumn("birth_year", F.col("p504thn").cast("double"))
    df = df.withColumn("region", F.col("birthpl").cast("double"))
    df = df.withColumn("age1974", F.lit(74.0) - F.col("birth_year"))
    df = df.withColumn("nin_clean", F.col("nin").cast("double"))
    df = df.withColumn("ch71_clean", F.col("ch71").cast("double"))
    df = df.withColumn("young_2_6", F.when(F.col("age1974").between(2, 6), 1.0).otherwise(0.0))
    df = df.withColumn("old_12_17", F.when(F.col("age1974").between(12, 17), 1.0).otherwise(0.0))
    df = df.withColumn("z_simple", F.col("nin_clean") * F.col("young_2_6"))
    for age in range(2, 13):
        df = df.withColumn(f"z_age_{age}", F.col("nin_clean") * F.when(F.col("age1974") == age, 1.0).otherwise(0.0))
    return df

def choose_sample(df: DataFrame, instrument_set: str) -> tuple[DataFrame, list[str], str]:
    # pick sample and instrument columns
    if instrument_set == "simple":
        sdf = df.filter((F.col("age1974").between(2, 6)) | (F.col("age1974").between(12, 17)))
        z_cols = ["z_simple"]
        sample_name = "ages 2--6 vs 12--17"
    elif instrument_set == "age_specific":
        sdf = df.filter(F.col("age1974").between(2, 24))
        z_cols = [f"z_age_{age}" for age in range(2, 13)]
        sample_name = "ages 2--12 instruments, ages 13--24 controls"
    else:
        raise ValueError(f"Unknown instrument_set={instrument_set!r}")
    needed = ["Y", "D", "birth_year", "region", "ch71_clean", "nin_clean"] + z_cols
    for col in needed:
        sdf = sdf.filter(F.col(col).isNotNull())
    return sdf, z_cols, sample_name

def add_fold_column(df: DataFrame) -> DataFrame:
    # give each row a fold number for cross fitting
    return df.withColumn("fold", (F.floor(F.rand(SEED) * F.lit(K_FOLDS))).cast("int"))

def add_interaction_columns(df: DataFrame) -> tuple[DataFrame, list[str]]:
    # make the cohort times ch71 controls
    stats = df.select(F.mean("ch71_clean"), F.stddev_pop("ch71_clean")).first()
    mean_ch, sd_ch = stats[0], stats[1] or 1.0
    df = df.withColumn("ch71_std", (F.col("ch71_clean") - F.lit(mean_ch)) / F.lit(sd_ch))
    cohorts = [r[0] for r in df.select("birth_year").distinct().orderBy("birth_year").collect()]
    interaction_cols = []
    for cohort in cohorts[1:]:
        name = f"cohort_{int(cohort)}_x_ch71"
        df = df.withColumn(name, F.when(F.col("birth_year") == cohort, F.col("ch71_std")).otherwise(0.0))
        interaction_cols.append(name)
    return df, interaction_cols

def build_feature_pipeline(interaction_cols: list[str]) -> Pipeline:
    # spark pipeline for district FE, cohort FE and the interactions
    indexers = [
        StringIndexer(inputCol="region", outputCol="region_idx", handleInvalid="keep"),
        StringIndexer(inputCol="birth_year", outputCol="birth_year_idx", handleInvalid="keep"),
    ]
    encoders = [
        OneHotEncoder(inputCol="region_idx", outputCol="region_ohe", dropLast=True),
        OneHotEncoder(inputCol="birth_year_idx", outputCol="birth_year_ohe", dropLast=True),
    ]
    assembler = VectorAssembler(
        inputCols=["region_ohe", "birth_year_ohe"] + interaction_cols,
        outputCol="controls",
        handleInvalid="keep",
    )
    return Pipeline(stages=indexers + encoders + [assembler])

def make_regressor(learner: str, label: str, prediction: str):
    # spark ML model for the nuisance step
    learner = learner.lower()
    if learner == "linear":
        return LinearRegression(featuresCol="controls", labelCol=label, predictionCol=prediction, regParam=0.0, elasticNetParam=0.0)
    if learner == "ridge":
        return LinearRegression(featuresCol="controls", labelCol=label, predictionCol=prediction, regParam=0.1, elasticNetParam=0.0)
    if learner == "lasso":
        return LinearRegression(featuresCol="controls", labelCol=label, predictionCol=prediction, regParam=0.01, elasticNetParam=1.0)
    if learner == "gbt":
        return GBTRegressor(featuresCol="controls", labelCol=label, predictionCol=prediction, maxIter=50, maxDepth=3, seed=SEED)
    if learner == "rf":
        return RandomForestRegressor(featuresCol="controls", labelCol=label, predictionCol=prediction, numTrees=100, maxDepth=6, seed=SEED)
    raise ValueError(f"Unknown learner={learner!r}")

def predict_residual_full(df: DataFrame, label: str, learner: str, pred_col: str, resid_col: str) -> DataFrame:
    # fit on the whole sample and get the residual
    model = make_regressor(learner, label, pred_col).fit(df)
    return model.transform(df).withColumn(resid_col, F.col(label) - F.col(pred_col))

def predict_residual_crossfit(df: DataFrame, label: str, learner: str, pred_col: str, resid_col: str) -> DataFrame:
    # cross fit: train outside the fold, predict inside it
    parts = []
    for k in range(K_FOLDS):
        train = df.filter(F.col("fold") != k)
        test = df.filter(F.col("fold") == k)
        model = make_regressor(learner, label, pred_col).fit(train)
        pred = model.transform(test).select("row_id", pred_col)
        parts.append(pred)
    preds = reduce(lambda a, b: a.unionByName(b), parts)
    return df.join(preds, on="row_id", how="inner").withColumn(resid_col, F.col(label) - F.col(pred_col))

def collect_residual_frame(df: DataFrame, y_col: str, d_col: str, z_cols: list[str]) -> pd.DataFrame:
    cols = [y_col, d_col] + z_cols
    return df.select(*cols).toPandas().dropna()

def first_stage_f(d: np.ndarray, Z: np.ndarray) -> float:
    q = Z.shape[1]
    d0 = d - d.mean()
    rss0 = float(d0 @ d0)
    beta = np.linalg.lstsq(Z, d, rcond=None)[0]
    resid = d - Z @ beta
    rss1 = float(resid @ resid)
    n = len(d)
    return ((rss0 - rss1) / q) / (rss1 / max(n - q, 1))

def iv_moments(pdf: pd.DataFrame, y_col: str, d_col: str, z_cols: list[str]) -> dict[str, float | int]:
    y = pdf[y_col].to_numpy(float)
    d = pdf[d_col].to_numpy(float)
    Z = pdf[z_cols].to_numpy(float)
    ZZ = Z.T @ Z
    Zy = Z.T @ y
    Zd = Z.T @ d
    theta = float((Zd.T @ np.linalg.solve(ZZ, Zy)) / (Zd.T @ np.linalg.solve(ZZ, Zd)))
    out = {"theta_iv": theta, "first_stage_F": first_stage_f(d, Z), "n": len(y), "q_instruments": Z.shape[1]}
    if Z.shape[1] == 1:
        fs = float((Z[:, 0] @ d) / (Z[:, 0] @ Z[:, 0]))
        rf = float((Z[:, 0] @ y) / (Z[:, 0] @ Z[:, 0]))
        out.update({"first_stage_pi": fs, "reduced_form_rho": rf, "wald_rho_over_pi": rf / fs})
    else:
        out.update({"first_stage_pi": np.nan, "reduced_form_rho": np.nan, "wald_rho_over_pi": np.nan})
    return out

def run_one_spec(spark: SparkSession, raw: DataFrame, instrument_set: str) -> tuple[list[dict], list[tuple[str, DataFrame]]]:
    # run classical and DML for one instrument set
    # the loop over LEARNERS does the same ML comparison as the local script
    sdf, z_cols, sample_name = choose_sample(raw, instrument_set)
    sdf, interaction_cols = add_interaction_columns(sdf)
    features_model = build_feature_pipeline(interaction_cols).fit(sdf)
    sdf = features_model.transform(sdf).cache()
    rows = []

    # classical layer: plain linear residualization on the full sample
    classical = sdf
    classical = predict_residual_full(classical, "Y", "linear", "Yhat_classical", "Ytilde_classical")
    classical = predict_residual_full(classical, "D", "linear", "Dhat_classical", "Dtilde_classical")
    z_resid_cols = []
    for z in z_cols:
        resid_name = f"{z}_tilde_classical"
        classical = predict_residual_full(classical, z, "linear", f"{z}_hat_classical", resid_name)
        z_resid_cols.append(resid_name)
    classical_pdf = collect_residual_frame(classical, "Ytilde_classical", "Dtilde_classical", z_resid_cols)
    row = iv_moments(classical_pdf, "Ytilde_classical", "Dtilde_classical", z_resid_cols)
    row.update({"layer": "classical", "learner": "linear_controls", "instrument_set": instrument_set, "sample": sample_name})
    rows.append(row)

    residuals_to_save = []
    # DML layer: cross fitted residuals
    sdf_cf = add_fold_column(sdf)
    for learner in LEARNERS:
        dml = sdf_cf
        dml = predict_residual_crossfit(dml, "Y", learner, f"Yhat_{learner}", f"Ytilde_{learner}")
        dml = predict_residual_crossfit(dml, "D", learner, f"Dhat_{learner}", f"Dtilde_{learner}")
        dml_z_cols = []
        for z in z_cols:
            resid_name = f"{z}_tilde_{learner}"
            dml = predict_residual_crossfit(dml, z, learner, f"{z}_hat_{learner}", resid_name)
            dml_z_cols.append(resid_name)
        dml_pdf = collect_residual_frame(dml, f"Ytilde_{learner}", f"Dtilde_{learner}", dml_z_cols)
        row = iv_moments(dml_pdf, f"Ytilde_{learner}", f"Dtilde_{learner}", dml_z_cols)
        row.update({"layer": "dml", "learner": learner, "instrument_set": instrument_set, "sample": sample_name})
        rows.append(row)
        keep = ["row_id", "fold", f"Ytilde_{learner}", f"Dtilde_{learner}"] + dml_z_cols
        residuals_to_save.append((learner, dml.select(*keep)))
    return rows, residuals_to_save

def main() -> None:
    spark = spark_session()
    raw = spark.read.option("header", True).option("inferSchema", True).csv(INPUT_PATH)
    raw = add_core_variables(raw).cache()

    all_rows = []
    residual_outputs = []
    for instrument_set in INSTRUMENT_SETS:
        rows, residuals = run_one_spec(spark, raw, instrument_set)
        all_rows.extend(rows)
        for learner, residual_df in residuals:
            residual_outputs.append((instrument_set, learner, residual_df))

    result_pdf = pd.DataFrame(all_rows)
    result_sdf = spark.createDataFrame(result_pdf)
    result_sdf.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{OUTPUT_PATH}/main_results_csv")
    result_sdf.write.mode("overwrite").parquet(f"{OUTPUT_PATH}/main_results_parquet")

    # table comparing DML across ML methods
    comparison_pdf = result_pdf.loc[result_pdf["layer"] == "dml"].copy()
    comparison_sdf = spark.createDataFrame(comparison_pdf)
    comparison_sdf.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{OUTPUT_PATH}/dml_ml_comparison_csv")
    comparison_sdf.write.mode("overwrite").parquet(f"{OUTPUT_PATH}/dml_ml_comparison_parquet")

    if SAVE_RESIDUALS:
        for instrument_set, learner, residuals in residual_outputs:
            residuals.write.mode("overwrite").parquet(f"{OUTPUT_PATH}/residuals_{instrument_set}_{learner}")

    print(result_pdf.to_string(index=False))
    print(f"Saved Spark/AWS results to {OUTPUT_PATH}")
    spark.stop()

if __name__ == "__main__":
    main()
