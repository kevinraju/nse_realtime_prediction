
import argparse
from pathlib import Path

import boto3
import sagemaker
from sagemaker import image_uris
from sagemaker.inputs import TrainingInput
from sagemaker.sklearn.estimator import SKLearn


# AWS configuration
REGION = "us-east-1"
PROFILE = "hanan"

BUCKET = "hanan-sagemaker-model-bucket"

DATA_URI = (
    f"s3://{BUCKET}/data/"
    "reliance_features_relative.csv"
)

OUTPUT_PATH = f"s3://{BUCKET}/output"
CODE_LOCATION = f"s3://{BUCKET}/code"

ROLE_ARN = (
    "arn:aws:iam::508139322670:"
    "role/AmazonSageMaker-ExecutionRole"
)

INSTANCE_TYPE = "ml.m5.xlarge"
FRAMEWORK_VERSION = "1.4-2"
PYTHON_VERSION = "py3"

QUOTA_CODE = "L-CCE2AFA6"

SOURCE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--launch",
        action="store_true",
        help="Submit the SageMaker training job."
    )

    args = parser.parse_args()

    # Connect using the existing AWS CLI profile
    boto_session = boto3.Session(
        profile_name=PROFILE,
        region_name=REGION
    )

    sm_session = sagemaker.Session(
        boto_session=boto_session
    )

    # Retrieve the official AWS training image
    image_uri = image_uris.retrieve(
        framework="sklearn",
        region=REGION,
        version=FRAMEWORK_VERSION,
        py_version=PYTHON_VERSION,
        instance_type=INSTANCE_TYPE
    )

    # Read the current training quota
    quota_client = boto_session.client("service-quotas")

    quota_response = quota_client.get_service_quota(
        ServiceCode="sagemaker",
        QuotaCode=QUOTA_CODE
    )

    quota_value = quota_response["Quota"]["Value"]

    print("\n========== SAGEMAKER CONFIGURATION ==========")
    print("Region:", REGION)
    print("Training data:", DATA_URI)
    print("Execution role:", ROLE_ARN)
    print("Instance type:", INSTANCE_TYPE)
    print("Framework version:", FRAMEWORK_VERSION)
    print("Python version:", PYTHON_VERSION)
    print("Container image:", image_uri)
    print("Output location:", OUTPUT_PATH)
    print("Available training quota:", quota_value)

    if not args.launch:
        print("\nDRY RUN COMPLETE")
        print("No SageMaker training job was submitted.")
        print("Use --launch only after quota approval.")
        return

    # Safety check: do not submit if quota is insufficient
    if quota_value < 1:
        raise SystemExit(
            "\nTRAINING NOT STARTED: "
            "The ml.m5.xlarge quota is still below 1."
        )

    # Configure the Scikit-learn estimator
    estimator = SKLearn(
        entry_point="sagemaker_train.py",
        source_dir=str(SOURCE_DIR),
        role=ROLE_ARN,
        instance_count=1,
        instance_type=INSTANCE_TYPE,
        framework_version=FRAMEWORK_VERSION,
        py_version=PYTHON_VERSION,
        output_path=OUTPUT_PATH,
        code_location=CODE_LOCATION,
        base_job_name="nse-direction-3class",
        sagemaker_session=sm_session
    )

    # Point SageMaker to the uploaded relative-feature dataset
    training_input = TrainingInput(
        s3_data=DATA_URI,
        content_type="text/csv"
    )

    print("\nSubmitting SageMaker training job...")

    estimator.fit(
        {"train": training_input},
        wait=True,
        logs="All"
    )

    print("\n========== SAGEMAKER JOB COMPLETE ==========")
    print("Training job:", estimator.latest_training_job.name)
    print("Model artifacts:", estimator.model_data)


if __name__ == "__main__":
    main()
