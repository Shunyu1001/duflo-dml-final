# Duflo DID/IV + DML on AWS EMR

Shunyu Hao and Wenbo Ding

MACS 30113 Large-Scale Computing for the Social Sciences, Spring 2026

## What this project does

This project estimates the return to schooling in Indonesia. We use data from Duflo 2001, which studied a large school construction program called INPRES. The Indonesian government built a lot of new schools in the 1970s, and children who were young enough to attend these schools ended up getting more education. We treat this as a natural experiment to figure out how much extra schooling increases wages.

We estimate the return to schooling in two ways. The first way is the classical method, where we run a difference-in-differences and instrumental variable regression like Duflo did in her original paper. The second way uses Double Machine Learning, or DML. DML comes from Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey, and Robins 2018. The idea is to use machine learning to predict the parts of wages and schooling that background variables can explain, then remove those predictions before running the IV regression. This helps because ML can catch nonlinear patterns that a plain linear model would miss.

The main outcome variable Y is the log of hourly wages. The treatment variable D is years of education. The instrument Z is the intensity of the school construction program interacted with whether a person was young enough to benefit from it. The control variables X include district fixed effects, birth cohort fixed effects, and interactions between cohort and a regional development measure called ch71.

## How the DML method works

The idea behind DML is to partial out the effect of control variables before running the IV regression. We do this in three steps.

First, we predict Y from X using a machine learning model. We call this prediction Y_hat. The residual Y_tilde is Y minus Y_hat. Second, we predict D from X and call the residual D_tilde. Third, we predict Z from X and call the residual Z_tilde.

After we have all three residuals, we run the IV regression using only the residuals. The formula is theta equals the sum of Z_tilde times Y_tilde divided by the sum of Z_tilde times D_tilde. This is the Wald ratio applied to the residualized variables.

One tricky part of DML is cross-fitting. If you use the same data to train the ML model and to compute the residuals, the estimate can be biased. So we split the data into K folds. For each fold, we train on the other folds and predict on the held-out fold. That way the predictions are always out-of-sample. We use K=5 in our main runs.

## Instrument specifications

We use two instrument specifications.

The simple specification uses Z = nin times a dummy for being age 2 to 6 in 1974. The sample keeps ages 2 to 6 and 12 to 17. The young group got exposed to the new schools, the old group did not. This gives the cleanest Wald/DID estimate.

The age-specific specification creates a separate instrument for each age from 2 to 12. Each one is nin times a dummy for that age. The sample is everyone age 2 to 24, with ages 13 to 24 as the comparison group. This is more like what Duflo actually used because it lets different ages have different exposure levels.

## Code structure

The project has about 1575 lines of Python across seven files.

run_local.py is the main local script. It loads the INPRES data, builds the variables, runs classical IV, and then does DML with scikit-learn. It supports Ridge, Lasso, GBT, and Random Forest. Results go to CSV files and plots.

run_spark_aws.py is the cloud version. It does basically the same thing as run_local.py but in PySpark. You run it on EMR with spark-submit. It reads from S3, writes back to S3. The Spark ML pipeline does the feature engineering with StringIndexer, OneHotEncoder, and VectorAssembler for the high-dimensional fixed effects. Cross-fitting trains on K-1 folds and predicts on the held-out fold, same as the local version.

run_repeated_splits.py runs the DML many times with different random seeds to see if the result is stable across fold assignments. It uses ProcessPoolExecutor to run the jobs in parallel. Each job is one combination of instrument set, learner, and seed.

run_numba_bootstrap.py bootstraps the DML IV moment for standard errors. It resamples rows with replacement and recomputes theta. If numba is installed it JIT-compiles the loop, otherwise it falls back to numpy.

run_gpu_dml.py is optional. It trains the nuisance models on GPU with RAPIDS cuML. Useful if you have a GPU machine and want faster model fitting.

aws_submit_emr.py is a small helper that uploads files to S3 and prints or submits the spark-submit command for EMR.

make_report.py reads the result CSVs and makes a Markdown and HTML report with tables and a bar chart.

## How to run locally

Install packages: pip install -r requirements.txt. Then just run python run_local.py. You can set environment variables to control things, for example:

INSTRUMENT_SETS=simple LEARNERS=ridge K_FOLDS=5 python run_local.py

Results go in the results/ folder. The main files are main_results.csv and dml_ml_comparison.csv.

## How to run on AWS EMR

Upload inpresdata.csv and run_spark_aws.py to S3. Also upload a bootstrap script that installs numpy, scikit-learn, pandas, and boto3 on the cluster nodes.

Create an EMR cluster with Spark. We used emr-7.5.0 with 1 m5.xlarge master and 3 m5.xlarge core nodes. Add the bootstrap script as a bootstrap action. Add a step with spark-submit pointing to run_spark_aws.py. You pass env vars through spark.yarn.appMasterEnv to tell the script where the input data is and where to write output. Set auto-terminate so the cluster shuts down when it finishes. Output goes to S3 as CSV and Parquet.

We really ran this on AWS. The cluster name was DML-Duflo-Final and the cluster ID was j-1FFLRWS5E7JCI. It used emr-7.5.0 with Spark 3.5.2. The Spark step was named DML-PLIV and the step ID was s-00424823H90GU0KBSRJ3. The step finished with status Completed. The run was on May 28 2026 and the step took about six minutes. The logs are saved in S3 at s3://aws-logs-830321411838-us-east-1/emr-logs and the results are saved at s3://aws-logs-830321411838-us-east-1/dml-outputs in both CSV and Parquet.

## Results

Our results are consistent with Duflo's findings. The classical IV estimate is about 0.075, so each extra year of schooling raises wages by roughly 7.5 percent. First stage F is about 21.5, so the instrument is strong enough.

The DML Ridge estimate is about 0.088, slightly higher. The first stage F goes up to around 25.4 too, which makes sense since ML absorbs more of the controls and leaves a cleaner residual.

We ran DML with Lasso as well and got similar numbers. So the estimate is not very sensitive to which ML method you pick.

## Scalable computing

We use three kinds of parallelism.

First, distributed computing with PySpark on EMR. run_spark_aws.py distributes data processing and model fitting across a Spark cluster with multiple executor nodes. The feature pipeline encodes the high-dimensional fixed effects and the ML models train in parallel.

Second, embarrassingly parallel repeated splits. run_repeated_splits.py farms out independent DML runs to CPU workers via ProcessPoolExecutor. Each job is one combo of instrument set, learner, and seed. No communication between jobs, so it scales linearly.

Third, optional GPU training with cuML. run_gpu_dml.py moves the nuisance model fitting to a GPU, which helps if you have large data or slow models like Random Forest.

## References

Duflo, E. 2001. Schooling and Labor Market Consequences of School Construction in Indonesia: Evidence from an Unusual Policy Experiment. American Economic Review 91(4), 795 to 813.

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., and Robins, J. 2018. Double/Debiased Machine Learning for Treatment and Structural Parameters. The Econometrics Journal 21(1), C1 to C68.
