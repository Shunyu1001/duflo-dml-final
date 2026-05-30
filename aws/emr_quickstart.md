# AWS / EMR Quickstart

How to run the Spark job on AWS EMR.

## 1. Upload data and code to S3

```bash
export BUCKET=s3://YOUR_BUCKET/duflo-dml
aws s3 cp data/inpresdata.csv $BUCKET/input/inpresdata.csv
aws s3 cp run_spark_aws.py $BUCKET/code/run_spark_aws.py
```

## 2. SSH into an EMR master node or use an EMR step

```bash
aws s3 cp $BUCKET/code/run_spark_aws.py .

INPUT_PATH=$BUCKET/input/inpresdata.csv \
OUTPUT_PATH=$BUCKET/output \
INSTRUMENT_SETS=simple,age_specific \
LEARNERS=ridge,lasso \
K_FOLDS=5 \
SAVE_RESIDUALS=1 \
spark-submit run_spark_aws.py
```

## 3. Download results

```bash
aws s3 cp --recursive $BUCKET/output ./aws_output
```

Main output folders:

```text
$BUCKET/output/main_results_csv
$BUCKET/output/main_results_parquet
$BUCKET/output/residuals_simple
$BUCKET/output/residuals_age_specific
```

Use `ridge` as the main learner. `gbt` and `rf` are extra ML methods. Treat them as robustness checks, since flexible models can overfit when taking out the instrument.
