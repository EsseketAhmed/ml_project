import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from main import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Churn_Modelling.csv"
MODEL_PATH = BASE_DIR / "models" / "classifier.joblib"

CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


@task(name="Install Dependencies")
def install_dependencies():
    requirements = BASE_DIR / "requirements.txt"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(requirements)],
        check=True,
    )


# CODE QUALITY TASKS


@task(name="Format Code - Black")
def format_code_task():
    subprocess.run(
        [sys.executable, "-m", "black"] + CODE_FILES,
        cwd=BASE_DIR,
        check=True,
    )


@task(name="Code Quality - Pylint")
def check_code_quality_task():
    subprocess.run(
        [sys.executable, "-m", "pylint", "--fail-under=0"] + CODE_FILES,
        cwd=BASE_DIR,
        check=True,
    )


@task(name="Security Scan - Bandit")
def check_security_task():
    result = subprocess.run(
        [sys.executable, "-m", "bandit"] + CODE_FILES,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
    )

    print(result.stdout)
    print(result.stderr)

    if result.returncode != 0:
        print("Bandit detected security warnings. Review the report above.")


@task(name="Unit Tests - Pytest")
def run_tests_task():
    subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=BASE_DIR,
        check=True,
    )


# DATA AND MODEL TASKS


@task(name="Prepare Data")
def prepare_data_task():
    X_train, X_test, y_train, y_test = prepare_data(str(DATA_PATH))
    return X_train, X_test, y_train, y_test


@task(name="Train Model")
def train_model_task(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Save Model")
def save_model_task(model):
    save_model(model, str(MODEL_PATH))


@task(name="Load Model")
def load_model_task():
    return load_model(str(MODEL_PATH))


@task(name="Evaluate Model")
def evaluate_model_task(model, X_test, y_test):
    accuracy = evaluate_model(model, X_test, y_test)
    print(f"Final Accuracy: {accuracy * 100:.2f}%")
    return accuracy


# FLOWS


@flow(name="code")
def code_flow():
    format_code_task()
    check_code_quality_task()
    check_security_task()
    run_tests_task()


@flow(name="all")
def all_flow():
    install_dependencies()
    code_flow()

    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, X_test, y_test)


@flow(name="train")
def train_flow():
    install_dependencies()
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    install_dependencies()
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, X_test, y_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Churn Prefect Pipeline")
    parser.add_argument(
        "--flow",
        choices=["all", "train", "evaluate", "code"],
        default="all",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow == "train":
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()
