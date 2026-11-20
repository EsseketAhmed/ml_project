
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def prepare_data(file_path):
    """Load, clean, encode and split the customer churn dataset."""

    df = pd.read_csv(file_path)

    # Remove unnecessary columns
    df = df.drop(columns=["Surname", "Geography"])

    # Encode Gender
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Separate features and target
    X = df.drop(columns=["Exited", "RowNumber", "CustomerId"])
    y = df["Exited"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=1
    )

    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """Train the Random Forest classification model."""

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model using accuracy and confusion matrix."""

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("\n===== MODEL EVALUATION =====")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return accuracy


def save_model(model, file_path="models/classifier.joblib"):
    """Save the trained model using Joblib."""

    Path(file_path).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, file_path)

    print(f"\nModel saved successfully: {file_path}")


def load_model(file_path="models/classifier.joblib"):
    """Load a previously saved model."""

    model = joblib.load(file_path)

    print("Model loaded successfully!")

    return model
