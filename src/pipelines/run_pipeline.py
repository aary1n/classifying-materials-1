# src/pipelines/run_pipeline.py

from __future__ import annotations

from typing import Tuple, Dict, Any
import numpy as np

from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
# later: from sklearn.neighbors import KNeighborsClassifier
# later: from sklearn.svm import SVC

from src.data.preprocessor import DataPreprocessor
from src.pipelines.base_pipeline import train_model, evaluate_model


# simple model registry – extend as team adds models
def build_model(model_name: str, **kwargs) -> BaseEstimator:
    if model_name == "logi_reg":
        return LogisticRegression(max_iter=500, **kwargs)
    elif model_name == "knn":
        return KNeighborsClassifier(**kwargs)
    elif model_name == "svm":
        return SVC(**kwargs)
    elif model_name == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            **kwargs,
        )        
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


def load_data_generic(
    csv_path: str,
    label_col: str = "label",
    test_size: float = 0.2,
    random_state: int = 42,
    dropna: bool = True,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    more flexible loader than base_pipeline.load_data(), which is fixed to dataset_1
    """
    prep = DataPreprocessor(
        csv_path=csv_path,
        label_col=label_col,
        test_size=test_size,
        random_state=random_state,
        dropna=dropna,
        scale=scale,
    )
    return prep.process()


def run_pipeline(
    csv_path: str,
    label_col: str = "label",
    model_name: str = "logi_reg",
    test_size: float = 0.2,
    random_state: int = 42,
    dropna: bool = True,
    model_kwargs: Dict[str, Any] | None = None,
):
    """
    high-level experiment runner

    - loads data
    - builds model from registry
    - trains
    - evaluates
    """
    if model_kwargs is None:
        model_kwargs = {}

    # tree models don't need scaling
    scale = model_name not in {"rf"} # so we only scale non-tree models

    # 1) data
    X_train, X_test, y_train, y_test = load_data_generic(
        csv_path=csv_path,
        label_col=label_col,
        test_size=test_size,
        random_state=random_state,
        dropna=dropna,
        scale=scale,
    )

    # 2) model
    model = build_model(model_name, **model_kwargs)

    # 3) train
    model = train_model(model, X_train, y_train)

    # 4) evaluate (prints + returns)
    acc, f1, cm = evaluate_model(model, X_test, y_test)

    return {
        "model_name": model_name,
        "accuracy": acc,
        "f1_weighted": f1,
        "confusion_matrix": cm,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run ML pipeline on a dataset.")

    parser.add_argument("--csv_path", type=str, default="data/raw/dataset_1.csv",
                        help="Path to input CSV file.")

    parser.add_argument("--label_col", type=str, default="label",
                        help="Name of the label column.")

    parser.add_argument("--model_name", type=str, default="logi_reg",
                        choices=["logi_reg", "knn", "svm", "rf"],
                        help="Model to use.")

    parser.add_argument("--test_size", type=float, default=0.2,
                        help="Train/test split size.")

    parser.add_argument("--random_state", type=int, default=42,
                        help="Random seed.")

    parser.add_argument("--dropna", action="store_true",
                        help="Drop rows with NA values.")

    parser.add_argument("--model_kwargs", type=str, default="{}",
                        help="JSON string of model-specific kwargs e.g. '{\"kernel\": \"rbf\"}'")

    args = parser.parse_args()

    # Parse the JSON safely
    try:
        model_kwargs = json.loads(args.model_kwargs)
    except json.JSONDecodeError:
        raise ValueError("model_kwargs must be valid JSON. Example: '{\"kernel\": \"rbf\"}'")

    results = run_pipeline(
        csv_path=args.csv_path,
        label_col=args.label_col,
        model_name=args.model_name,
        test_size=args.test_size,
        random_state=args.random_state,
        dropna=args.dropna,
        model_kwargs=model_kwargs,
    )

    print("\nResults summary:", results)
   

# NEW: CLI IMPLEMENTATION!!!! try terminal commnands like:
# python -m src.pipelines.run_pipeline --model_name logi_reg
# python -m src.pipelines.run_pipeline --model_name knn
# python -m src.pipelines.run_pipeline --model_name rf
# python -m src.pipelines.run_pipeline --model_name svm --model_kwargs "{\"kernel\": \"rbf\"}"

# make sure your terminal is using cmd, not PowerShell

