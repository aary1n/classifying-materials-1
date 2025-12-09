# src/models/feature_importance.py
# CHOOSE BEST FEATURE FOR DATASET 1
from sklearn.inspection import permutation_importance

#using permutation to scramble the data for feature 5 (band gap)
perm_importance = permutation_importance(
    best_model_D1, X_test_scaled, y_test, 
    n_repeats=10, random_state=42, scoring='f1'
)

# Plot feature importance
import matplotlib.pyplot as plt
#features = [f'feature_{i+1}' for i in range(X_test_scaled.shape[1])]
# Before scaling
original_features = [
    'density', 'vacancy_content', 'melting_temperature', 'heat_conducitivty',
    'band_gap', 'crystallinity_index', 'thermal_expansion_coeff',
    'young_modulus', 'hardness', 'lattice_parameter'
]
# After scaling, use original_features for plotting
features = original_features
sorted_idx = perm_importance.importances_mean.argsort()

plt.barh(range(len(sorted_idx)), perm_importance.importances_mean[sorted_idx])
plt.yticks(range(len(sorted_idx)), [features[i] for i in sorted_idx])
plt.xlabel('Permutation Importance')
plt.title('Feature Importance - K Nearest Neighbours (Dataset 1)')
plt.tight_layout()
plt.show()

# Also added the numerical values just so we can see the actual values
print("Permutation importances:")
for i, imp in enumerate(perm_importance.importances_mean):
    print(f"  feature_{i+1}: {imp:.4f} ± {perm_importance.importances_std[i]:.4f}")
