"""
Run the prediction pipeline locally against in-memory AWS.

Downloads one gameweek's raw data from the prod bucket (read only), runs the
feature processor, inference, prediction loader and API handlers with moto,
then compares the result with the predictions prod produced.

Usage:
    python scripts/run_local_pipeline.py --gameweek 16
    python scripts/run_local_pipeline.py --gameweek 16 --model-dir models/
"""

import argparse
import io
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import boto3
import pandas as pd
import yaml
from botocore.exceptions import ClientError
from moto import mock_aws

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lambdas"))

PROD_BUCKET = "fpl-ml-data-prod"
LOCAL_NAME = "local"
REGION = "ap-southeast-2"
MODEL_FILES = ("model.xgb", "model_haul.xgb", "model_metadata.json")
COMPARED_COLUMNS = ("predicted_points", "haul_probability", "rank_score")


def download_inputs(
    gameweek: int, season: str, model_dir: str | None
) -> tuple[dict[str, bytes], bytes | None]:
    """Fetch raw data, model files and prod's predictions, if it made any."""
    s3 = boto3.client("s3", region_name=REGION)

    def read(key: str) -> bytes:
        return s3.get_object(Bucket=PROD_BUCKET, Key=key)["Body"].read()

    raw = f"raw/season_{season}/gw{gameweek}"
    files = {
        key: read(key)
        for key in (
            f"{raw}_bootstrap.json",
            f"{raw}_fixtures.json",
            f"{raw}_player_histories.json",
        )
    }
    for name in MODEL_FILES:
        key = f"models/{name}"
        files[key] = Path(model_dir, name).read_bytes() if model_dir else read(key)

    try:
        expected = read(f"predictions/season_{season}/gw{gameweek}_predictions.json")
    except ClientError as error:
        if error.response["Error"]["Code"] != "NoSuchKey":
            raise
        expected = None
    return files, expected


def table_definition() -> dict:
    """Read the predictions table from the SAM template so the two cannot drift."""

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_multi_constructor("!", lambda loader, suffix, node: None)
    template = yaml.load((ROOT / "template.yaml").read_text(), Loader)
    properties = template["Resources"]["FPLPredictionsTable"]["Properties"]
    keys = (
        "BillingMode",
        "AttributeDefinitions",
        "KeySchema",
        "GlobalSecondaryIndexes",
    )
    return {"TableName": LOCAL_NAME} | {key: properties[key] for key in keys}


@mock_aws
def run_pipeline(gameweek: int, season: str, files: dict[str, bytes]) -> bytes:
    """Run every step after the FPL API fetch and return the predictions file."""
    os.environ.update(BUCKET_NAME=LOCAL_NAME, TABLE_NAME=LOCAL_NAME)
    os.environ["AWS_DEFAULT_REGION"] = REGION
    os.environ.pop("AWS_ENDPOINT_URL", None)

    # The handlers read their configuration at import time.
    from api_handler.handler import handler as api
    from feature_processor.handler import handler as process_features
    from inference.handler import handler as run_inference
    from prediction_loader.handler import handler as load_predictions

    logging.getLogger().setLevel(logging.WARNING)

    s3 = boto3.client("s3", region_name=REGION)
    s3.create_bucket(
        Bucket=LOCAL_NAME,
        CreateBucketConfiguration={"LocationConstraint": REGION},
    )
    for key, body in files.items():
        s3.put_object(Bucket=LOCAL_NAME, Key=key, Body=body)
    boto3.client("dynamodb", region_name=REGION).create_table(**table_definition())

    target = {"gameweek": gameweek, "season": season}
    features = process_features({**target, "mode": "prediction"}, None)
    if features["statusCode"] != 200:
        raise RuntimeError(f"Feature processing failed: {features}")
    inference = run_inference(
        {**target, "features_file": features["features_file"]}, None
    )
    predictions_key = inference["predictions_key"]
    loaded = load_predictions({**target, "predictions_key": predictions_key}, None)
    print(f"Loaded {loaded['items_written']} predictions")

    # Ask for every player: moto applies a query's Limit before sorting, so a small
    # limit would return the wrong top scorers.
    response = api(
        {
            "httpMethod": "GET",
            "path": "/top",
            "queryStringParameters": {"gameweek": str(gameweek), "limit": "1000"},
            "headers": {},
            "requestContext": {"stage": LOCAL_NAME, "requestId": LOCAL_NAME},
        },
        SimpleNamespace(
            function_name=LOCAL_NAME,
            memory_limit_in_mb=256,
            invoked_function_arn=LOCAL_NAME,
            aws_request_id=LOCAL_NAME,
        ),
    )
    if response["statusCode"] != 200:
        raise RuntimeError(f"API request failed: {response}")
    for player in json.loads(response["body"])["predictions"][:5]:
        print(f"  {player['player_name']:<20} {player['predicted_points']:.2f}")

    return s3.get_object(Bucket=LOCAL_NAME, Key=predictions_key)["Body"].read()


def compare(actual: bytes, expected: bytes) -> bool:
    """Print how far local predictions are from prod's; True when identical."""
    local = pd.read_json(io.BytesIO(actual), orient="records").set_index("player_id")
    prod = pd.read_json(io.BytesIO(expected), orient="records").set_index("player_id")
    identical = set(local.index) == set(prod.index)
    print(f"Players: {len(local)} local, {len(prod)} prod")
    for column in COMPARED_COLUMNS:
        # Aligns on player_id; a value missing on one side only counts as different.
        difference = (local[column] - prod[column]).abs()
        both_missing = (
            local[column].reindex(difference.index).isna()
            & prod[column].reindex(difference.index).isna()
        )
        changed = int(((difference != 0) & ~both_missing).sum())
        identical = identical and changed == 0
        print(f"  {column}: {changed} differ, largest gap {difference.max():.2f}")
    return identical


def main() -> None:
    from common.fpl_api import FPLApiClient

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--gameweek", type=int, required=True)
    parser.add_argument("--season", help="Season as YYYY_YY (default: current)")
    parser.add_argument(
        "--model-dir", help="Use local model files instead of prod's current model"
    )
    args = parser.parse_args()

    with FPLApiClient() as fpl:
        season = args.season or fpl.get_season_string()
    files, expected = download_inputs(args.gameweek, season, args.model_dir)
    actual = run_pipeline(args.gameweek, season, files)

    if expected is None:
        print("Prod has no predictions for this gameweek to compare with")
    elif compare(actual, expected):
        print("Identical to prod")
    else:
        print("Different from prod (expected after a model or feature change)")


if __name__ == "__main__":
    main()
