import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from data_preprocessor import DataPreprocessor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import learning_curve, GridSearchCV


# ---------------------------------------------------------
# STEP 1 — Preprocess the dataset (single clean pipeline)
# ---------------------------------------------------------

csv_path = "/Users/vanessazhang/Desktop/Machine Learning Python project/original data set 2 csv version.csv"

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
disp = ConfusionMatrixDisplay.from_predictions(y_test, preds, cmap= 'Blues')
disp.ax_.set_xticklabels(['0', '1'])
disp.ax_.set_yticklabels(['0', '1'])
plt.title("Confusion Matrix — RF (Dataset 2)")
plt.show()



# ---------------------------------------------------------
# STEP 8 — Feature Importance Plot
# ---------------------------------------------------------
importances = model.feature_importances_
feature_names = prep.feature_names_

plt.figure(figsize=(10, 6))

# ✅ Horizontal bar chart (axes switched)
plt.barh(feature_names, importances)

plt.title("Feature Importance — RF (Dataset 2)")
plt.xlabel("Importance")   # swapped
plt.ylabel("Features")     # swapped

plt.tight_layout()
plt.show()




# ---------------------------------------------------------
# STEP 9 — Learning Curve (train size vs accuracy)
# ---------------------------------------------------------
print("Displaying Learning Curve...")
train_sizes, train_scores, val_scores = learning_curve(
    model,
    np.concatenate((X_train, X_test)),   # use full data for the curve
    np.concatenate((y_train, y_test)),
    cv=5,
    scoring="accuracy",
    train_sizes=np.linspace(0.02, 1.0, 20),
    shuffle=True,
    random_state=42
)

train_mean = train_scores.mean(axis=1)
val_mean = val_scores.mean(axis=1)

plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, label="Training Scores",marker='o', markersize=6)
plt.plot(train_sizes, val_mean, label="Test Scores",marker='o', markersize=6)
plt.xlabel("Number of Training Samples")
plt.ylabel("Accuracy")
plt.title("Learning Curve — RF (Dataset 2)")
plt.legend(loc="lower right")
plt.ylim(0.7, 1.0)
plt.grid(True)
plt.show(block=False)
plt.show()



# ---------------------------------------------------------
# STEP 10 — Minimum datapoints required for ≥ 70% accuracy
# ---------------------------------------------------------

required_accuracy = 0.70
min_samples_for_70 = None

for samples, score in zip(train_sizes, val_mean):
    if score >= required_accuracy:
        min_samples_for_70 = int(samples)
        break

print("\n=== DATA REQUIREMENT ANALYSIS ===")
if min_samples_for_70 is not None:
    print(f"Minimum datapoints required for 70% accuracy: {min_samples_for_70}")
else:
    print("Model did not reach 70% accuracy with available training sizes.")
