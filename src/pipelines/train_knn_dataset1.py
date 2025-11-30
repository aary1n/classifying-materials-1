# src/pipelines/train_knn_dataset1.py

from pathlib import Path
import joblib

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

from src.data.preprocessor import DataPreprocessor
from src.pipelines.base_pipeline import evaluate_model  # if you already have this

def main():
    prep = DataPreprocessor(
        csv_path="data/raw/dataset_1.csv",
        label_col="label",
    )
    X_train_scaled, X_test_scaled, y_train, y_test = prep.process()

    param_grid = {
        "n_neighbors": range(1, 21),
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"],
    }

    knn = KNeighborsClassifier()
    grid_search = GridSearchCV(
        knn,
        param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(X_train_scaled, y_train)

    print("Best Parameters:", grid_search.best_params_)

    # final model
    best_knn = grid_search.best_estimator_
    best_knn.fit(X_train_scaled, y_train)

    # evaluate using your existing helper
    evaluate_model(best_knn, X_test_scaled, y_test, model_name="KNN_dataset1")

    # save to results/models/
    models_dir = Path("results/models")
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_knn, models_dir / "knn_dataset1_best.pkl")

if __name__ == "__main__":
    main()
