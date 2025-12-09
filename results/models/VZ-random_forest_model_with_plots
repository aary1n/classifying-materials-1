from data_preprocessor import DataPreprocessor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import time

# ------------------------------------
# STEP 1 — Start timing
# ------------------------------------
start = time.time()

prep = DataPreprocessor(
    csv_path="/Users/vanessazhang/Desktop/Machine Learning Python project/dataset1_clean.csv",
    label_col="Conductivity",
    dropna=False,
    scale=False
)

X_train, X_test, y_train, y_test = prep.process()

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42
)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

# ------------------------------------
# STEP 2 — END TIMING (NO PLOTS YET!)
# ------------------------------------
end = time.time()
print(f"\nProcessing + training time: {end - start:.4f} seconds\n")

# ------------------------------------
# STEP 3 — Accuracy + confusion matrix
# ------------------------------------
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)

# ---- Create confusion matrix figure (NO SHOW YET)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["0", "1"],
    yticklabels=["0", "1"]
)
plt.title("Confusion Matrix — RF (Dataset 1)")
plt.xlabel("Predicted label")
plt.ylabel("Actual label")

# ------------------------------------
# STEP 4 — Feature importance
# ------------------------------------
importances = rf.feature_importances_
feature_names = prep.feature_names_

print("\nFEATURE IMPORTANCE TABLE:")
for name, importance in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True):
    print(f"{name}: {importance:.4f}")

# ---- Create feature importance plot (NO SHOW YET)
plt.figure(figsize=(12, 6))
sns.barplot(x=importances, y=feature_names, orient="h")
plt.title("Feature Importance — RF (Dataset 1)")
plt.xlabel("Importance")
plt.ylabel("Feature")

# ------------------------------------
# STEP 5 — FINALLY SHOW BOTH PLOTS
# ------------------------------------
plt.show()
