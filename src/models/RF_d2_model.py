        #Code written by Vanessa Zhang

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from src.data.preprocessor import DataPreprocessor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import learning_curve, GridSearchCV
from sklearn.utils import shuffle


# ---------------------------------------------------------
# STEP 1 — Preprocess the dataset (single clean pipeline)
# ---------------------------------------------------------

csv_path = "data/raw/dataset_2.csv"

prep = DataPreprocessor(csv_path=csv_path, label_col="label")
X_train, X_test, y_train, y_test = prep.process()
joblib.dump(prep, "preprocessor.pkl")
print("Preprocessor saved as preprocessor.pkl")




# ---------------------------------------------------------
# STEP 2 — GRID SEARCH (find best parameters BEFORE training)
# ---------------------------------------------------------

print("Running Grid Search for best Random Forest parameters...")

base_model = RandomForestClassifier(random_state=42)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 5, 10]
}

grid = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    scoring='accuracy',
    cv=5,
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_params = grid.best_params_
print("Best parameters found:", best_params)
print(f"Best CV accuracy: {grid.best_score_:.4f}")



# ---------------------------------------------------------
# STEP 3 — Train FINAL Random Forest model using best params
# ---------------------------------------------------------

start_time = time.time()

model = RandomForestClassifier(
    n_estimators=best_params['n_estimators'],
    max_depth=best_params['max_depth'],
    random_state=42
)

model.fit(X_train, y_train)
joblib.dump(model, "rf_model.pkl")
print("Model saved as rf_model.pkl")



# ---------------------------------------------------------
# STEP 4 — Prediction
# ---------------------------------------------------------

preds = model.predict(X_test)



# ---------------------------------------------------------
# STEP 5 — Stop timing
# ---------------------------------------------------------

end_time = time.time()
processing_time = end_time - start_time



# ---------------------------------------------------------
# STEP 6 — Compute Accuracy, F1, Recall (Test Set)
# ---------------------------------------------------------

accuracy = accuracy_score(y_test, preds)
f1 = f1_score(y_test, preds)
recall = recall_score(y_test, preds)

print("\n=== MODEL PERFORMANCE ON TEST SET ===")
print(f"Accuracy: {accuracy:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"Recall: {recall:.4f}")
print(f"\nProcessing time (train + predict): {processing_time:.4f} seconds\n")



# ---------------------------------------------------------
# STEP 7 — Confusion Matrix (Plot)
# ---------------------------------------------------------

print("Displaying Confusion Matrix...")
ConfusionMatrixDisplay.from_predictions(y_test, preds)
plt.title("Confusion Matrix — Random Forest (Dataset 2)")
plt.show()



# ---------------------------------------------------------
# STEP 8 — Feature Importance Plot
# ---------------------------------------------------------

importances = model.feature_importances_
feature_names = prep.feature_names_

plt.figure(figsize=(10, 6))
plt.bar(feature_names, importances)
plt.title("Feature Importance — Random Forest")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()



# ---------------------------------------------------------
# STEP 9 — Learning Curve (train size vs accuracy)
# ---------------------------------------------------------
print("Displaying Learning Curve...")

train_sizes = np.linspace(0.05, 1.0, 20)
train_sizes = (train_sizes * len(X_train)).astype(int)

train_accuracies = []
test_accuracies = []
min_samples_for_70 = None

for size in train_sizes:
    # Shuffle and take first "size" samples from training data
    X_sub, y_sub = shuffle(X_train, y_train, random_state=42)
    X_sub = X_sub[:size]
    y_sub = y_sub[:size]

    # Train model on subset
    model_sub = RandomForestClassifier(
        n_estimators=best_params['n_estimators'],
        max_depth=best_params['max_depth'],
        random_state=42
    )
    model_sub.fit(X_sub, y_sub)

    # Training accuracy (on the subset itself)
    train_pred = model_sub.predict(X_sub)
    train_acc = accuracy_score(y_sub, train_pred)
    train_accuracies.append(train_acc)

    # Test accuracy (on real test set)
    test_pred = model_sub.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    test_accuracies.append(test_acc)

    # Record minimum sample size reaching 70% test accuracy
    if test_acc >= 0.70 and min_samples_for_70 is None:
        min_samples_for_70 = size


# ------------------------------------------------------------
# STEP 9 —Print Minimum Sample Requirement
# ------------------------------------------------------------

print("\n=== MINIMUM SAMPLES FOR ≥70% TEST ACCURACY ===")
if min_samples_for_70 is not None:
    print(f"Minimum training samples needed: {min_samples_for_70}")
else:
    print("Model did not reach ≥70% accuracy on the test set.")


# ------------------------------------------------------------
# STEP 10 —Plot Learning Curve
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_accuracies, marker='o', label="Training Accuracy")
plt.plot(train_sizes, test_accuracies, marker='o', label="Test Accuracy")

plt.xlabel("Number of Training Samples")
plt.ylabel("Accuracy")
plt.title("Learning Curve - Random Forest(Training vs Test Accuracy)")
plt.ylim(0.7, 1.0)
plt.text(min_samples_for_70, 0.72, "14 samples reached ≥ 70%", color='red')
plt.grid(True)
plt.legend()
plt.show()
