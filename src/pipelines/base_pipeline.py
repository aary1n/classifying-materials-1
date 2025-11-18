# src/pipelines/base_pipeline.py

"""
base pipeline skeleton for the ML workflow.

handles:
- loading and preprocessing data
- placeholder model training
- placeholder evaluation structure

fill in as needed once models are implemented.
"""

from __future__ import annotations

from typing import Tuple, Any
import numpy as np

from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression

from src.data.preprocessor import DataPreprocessor


def load_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    load and preprocess the dataset using the DataPreprocessor

    returns:
    -------
    X_train, X_test, y_train, y_test : np.ndarray
        train/test feature matrices and label arrays
    """

    # remember...
    # "in scripts we can just do
    # prep = DataPreprocessor(csv_path="...", label_col="label")
    # X_train, X_test, y_train, y_test = prep.process()"
    prep = DataPreprocessor(
        csv_path="data/raw/dataset_1.csv",
        label_col="label",
        test_size=0.2,
        random_state=42,
        dropna=True
    )
    return prep.process()


def train_model(model: BaseEstimator, X_train: np.ndarray, y_train:np.ndarray) -> Any:
    """
    fit a scikit-learn compatible model on the training data

    parameters:
    ----------
    model : BaseEstimator
        any sklearn-style estimator with a .fit method
    X_train : np.ndarray
        training features
    y_train : np.ndarray
        training labels

    returns:
    -------
    model : BaseEstimator
        the fitted model
    """
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: BaseEstimator, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """
    evaluate a trained classifier on test data

    parameters:
    ----------
    model : BaseEstimator
        trained model with a .predict method
    X_test : np.ndarray
        test features
    y_test : np.ndarray
        true test labels

    returns:
    -------
    acc : float
        accuracy score
    f1 : float
        weighted F1 score
    cm : np.ndarray
        confusion matrix
    """
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")
    cm = confusion_matrix(y_test, preds)

    print("Accuracy:", acc)
    print("Weighted F1:", f1)
    print("Confusion Matrix:\n", cm)

    return acc, f1, cm


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()

    # placeholder example model
    model = LogisticRegression(max_iter=500)
    model = train_model(model, X_train, y_train)

    print("\n=== Evaluation ===")
    evaluate_model(model, X_test, y_test)
