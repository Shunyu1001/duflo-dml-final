"""
Helper for running the Spark job on EMR.

The real work is in run_spark_aws.py. This helper just uploads the data and
the script to S3, prints the spark-submit command, and can submit it to an
existing EMR cluster. It prints the commands so you can see what it does.

Env vars:
    AWS_BUCKET         the S3 bucket
    AWS_PREFIX         S3 prefix, default duflo-dml
    LOCAL_DATA         local csv path, default data/inpresdata.csv
    LOCAL_SCRIPT       local spark script, default run_spark_aws.py
    EMR_CLUSTER_ID     cluster id, if empty it only uploads and prints
    DRY_RUN            1 means print only, 0 means actually do it
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

AWS_BUCKET = os.getenv("AWS_BUCKET", "")
AWS_PREFIX = os.getenv("AWS_PREFIX", "duflo-dml").strip("/")
LOCAL_DATA = Path(os.getenv("LOCAL_DATA", "data/inpresdata.csv"))
LOCAL_SCRIPT = Path(os.getenv("LOCAL_SCRIPT", "run_spark_aws.py"))
EMR_CLUSTER_ID = os.getenv("EMR_CLUSTER_ID", "")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
DRY_RUN = os.getenv("DRY_RUN", "1") == "1"
INSTRUMENT_SETS = os.getenv("INSTRUMENT_SETS", "simple,age_specific")
LEARNERS = os.getenv("LEARNERS", "ridge,lasso")
K_FOLDS = os.getenv("K_FOLDS", "5")
USE_WEIGHTS = os.getenv("USE_WEIGHTS", "0")

def require_bucket() -> str:
    # return the bucket or stop with a clear message
    if not AWS_BUCKET:
        raise ValueError("Set AWS_BUCKET before running this helper, e.g. AWS_BUCKET=my-class-bucket.")
    return AWS_BUCKET

def s3_uri(*parts: str) -> str:
    # build a full s3 uri
    bucket = require_bucket()
    key_parts = [AWS_PREFIX] + [p.strip("/") for p in parts if p]
    key = "/".join(key_parts)
    return f"s3://{bucket}/{key}"

def s3_key(*parts: str) -> str:
    # build the key part without the bucket
    key_parts = [AWS_PREFIX] + [p.strip("/") for p in parts if p]
    return "/".join(key_parts)

def boto3_client(service: str):
    # make a boto3 client only when we really need it
    try:
        import boto3  # type: ignore
    except Exception as exc:
        raise RuntimeError("boto3 is required for non-dry-run AWS actions. Install boto3 first.") from exc
    return boto3.client(service, region_name=AWS_REGION)

def upload_file(local_path: Path, key: str) -> str:
    # upload one file to s3
    bucket = require_bucket()
    uri = f"s3://{bucket}/{key}"
    if DRY_RUN:
        print(f"DRY RUN: would upload {local_path} -> {uri}")
        return uri
    if not local_path.exists():
        raise FileNotFoundError(local_path)
    s3 = boto3_client("s3")
    s3.upload_file(str(local_path), bucket, key)
    print(f"Uploaded {local_path} -> {uri}")
    return uri

def upload_project_files() -> dict[str, str]:
    # upload the data and the spark script
    data_uri = upload_file(LOCAL_DATA, s3_key("input", LOCAL_DATA.name))
    script_uri = upload_file(LOCAL_SCRIPT, s3_key("code", LOCAL_SCRIPT.name))
    return {"data_uri": data_uri, "script_uri": script_uri, "output_uri": s3_uri("output")}

def spark_submit_args(script_uri: str, data_uri: str, output_uri: str) -> list[str]:
    # spark-submit args for command-runner.jar
    return [
        "spark-submit",
        "--deploy-mode",
        "client",
        script_uri,
    ]

def emr_step_config(script_uri: str, data_uri: str, output_uri: str) -> dict:
    # EMR step that sets the env vars then runs spark
    bash_command = " ".join(
        [
            f"INPUT_PATH={data_uri}",
            f"OUTPUT_PATH={output_uri}",
            f"INSTRUMENT_SETS={INSTRUMENT_SETS}",
            f"LEARNERS={LEARNERS}",
            f"K_FOLDS={K_FOLDS}",
            f"USE_WEIGHTS={USE_WEIGHTS}",
            "spark-submit",
            script_uri,
        ]
    )
    return {
        "Name": "duflo-dml-spark-job",
        "ActionOnFailure": "CONTINUE",
        "HadoopJarStep": {
            "Jar": "command-runner.jar",
            "Args": ["bash", "-lc", bash_command],
        },
    }

def submit_step(step: dict) -> str | None:
    # send the step to the cluster unless this is a dry run
    if not EMR_CLUSTER_ID:
        print("EMR_CLUSTER_ID is empty, so no step will be submitted.")
        return None
    if DRY_RUN:
        print(f"DRY RUN: would submit step to cluster {EMR_CLUSTER_ID}")
        print(json.dumps(step, indent=2))
        return None
    emr = boto3_client("emr")
    response = emr.add_job_flow_steps(JobFlowId=EMR_CLUSTER_ID, Steps=[step])
    step_id = response["StepIds"][0]
    print(f"Submitted EMR step {step_id} to cluster {EMR_CLUSTER_ID}")
    return step_id

def print_manual_commands(uris: dict[str, str]) -> None:
    # print the commands so you can run them by hand if you want
    print("\nManual upload commands:")
    print(f"aws s3 cp {LOCAL_DATA} {uris['data_uri']}")
    print(f"aws s3 cp {LOCAL_SCRIPT} {uris['script_uri']}")
    print("\nManual command to run on EMR master node:")
    print(
        f"INPUT_PATH={uris['data_uri']} \\\n"
        f"OUTPUT_PATH={uris['output_uri']} \\\n"
        f"INSTRUMENT_SETS={INSTRUMENT_SETS} \\\n"
        f"LEARNERS={LEARNERS} \\\n"
        f"K_FOLDS={K_FOLDS} \\\n"
        f"USE_WEIGHTS={USE_WEIGHTS} \\\n"
        f"spark-submit {uris['script_uri']}"
    )

def write_manifest(uris: dict[str, str], step_id: str | None) -> None:
    # save a small json with the run settings
    manifest = {
        "aws_bucket": AWS_BUCKET,
        "aws_prefix": AWS_PREFIX,
        "aws_region": AWS_REGION,
        "dry_run": DRY_RUN,
        "emr_cluster_id": EMR_CLUSTER_ID,
        "emr_step_id": step_id,
        "instrument_sets": INSTRUMENT_SETS,
        "learners": LEARNERS,
        "k_folds": K_FOLDS,
        "use_weights": USE_WEIGHTS,
        **uris,
    }
    path = Path("aws_run_manifest.json")
    path.write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {path}")

def main() -> None:
    uris = upload_project_files()
    print_manual_commands(uris)
    step = emr_step_config(uris["script_uri"], uris["data_uri"], uris["output_uri"])
    step_id = submit_step(step)
    write_manifest(uris, step_id)

if __name__ == "__main__":
    main()
