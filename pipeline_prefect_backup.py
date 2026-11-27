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
    load_model
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Churn_Modelling.csv"
MODEL_PATH = BASE_DIR / "models" / "classifier.joblib"
REQUIREMENTS_PATH = BASE_DIR / "requirements.txt"


# ==========================================
# TASK 1 - INSTALL DEPENDENCIES
# ==========================================

@task(name="Install Dependencies")
def install_dependencies():

    print("Installing project dependencies...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(REQUIREMENTS_PATH)
        ],
        check=True
    )

    print("Dependencies installed successfully!")


# ==========================================
# TASK 2 - PREPARE DATA
# ==========================================

@task(name="Prepare Data")
def prepare_data_task():

    print("Preparing dataset...")

    X_train, X_test, y_train, y_test = prepare_data(
        str(DATA_PATH)
    )

    print("Data preparation completed!")

    return X_train, X_test, y_train, y_test


# ==========================================
# TASK 3 - TRAIN MODEL
# ==========================================

@task(name="Train Model")
def train_model_task(X_train, y_train):

    print("Training Random Forest model...")

    model = train_model(X_train, y_train)

    print("Model training completed!")

    return model


# ==========================================
# TASK 4 - SAVE MODEL
# ==========================================

@task(name="Save Model")
def save_model_task(model):

    print("Saving model...")

    save_model(model, str(MODEL_PATH))

    print("Model saved successfully!")


# ==========================================
# TASK 5 - LOAD MODEL
# ==========================================

@task(name="Load Model")
def load_model_task():

    print("Loading saved model...")

    model = load_model(str(MODEL_PATH))

    return model


# ==========================================
# TASK 6 - EVALUATE MODEL
# ==========================================

@task(name="Evaluate Model")
def evaluate_model_task(model, X_test, y_test):

    print("Evaluating model...")

    accuracy = evaluate_model(model, X_test, y_test)

    print(f"Final Accuracy: {accuracy * 100:.2f}%")

    return accuracy


# ==========================================
# FLOW 1 - ALL
# ==========================================

@flow(name="all")
def all_flow():

    install_dependencies()

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = train_model_task(X_train, y_train)

    save_model_task(model)

    evaluate_model_task(model, X_test, y_test)


# ==========================================
# FLOW 2 - TRAIN
# ==========================================

@flow(name="train")
def train_flow():

    install_dependencies()

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = train_model_task(X_train, y_train)

    save_model_task(model)


# ==========================================
# FLOW 3 - EVALUATE
# ==========================================

@flow(name="evaluate")
def evaluate_flow():

    install_dependencies()

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    evaluate_model_task(model, X_test, y_test)


# ==========================================
# MAIN - COMMAND LINE
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Customer Churn Prefect Pipeline"
    )

    parser.add_argument(
        "--flow",
        choices=["all", "train", "evaluate"],
        default="all"
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "train":
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()
