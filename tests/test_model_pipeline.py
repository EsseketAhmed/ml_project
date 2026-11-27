import numpy as np
from sklearn.tree import DecisionTreeClassifier

from model_pipeline import evaluate_model


def test_evaluate_model_returns_accuracy():
    X_train = np.array([[0], [1], [2], [3]])
    y_train = np.array([0, 0, 1, 1])

    X_test = np.array([[0.5], [2.5]])
    y_test = np.array([0, 1])

    model = DecisionTreeClassifier(max_depth=1, random_state=42)
    model.fit(X_train, y_train)

    accuracy = evaluate_model(model, X_test, y_test)

    assert accuracy == 1.0
