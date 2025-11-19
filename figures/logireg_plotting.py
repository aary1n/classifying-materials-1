import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

def plot_feature_vs_label(data, feature_col, label_col='label', yes_no_col='Yes/No'):
    # Drop/filter-out rows with missing feature or label
    filtered = data.dropna(subset=[feature_col, yes_no_col])
    
    X = filtered[feature_col].to_numpy().reshape(-1, 1)
    y = filtered[yes_no_col].to_numpy()
    
    logistic = LogisticRegression().fit(X, y)
    
    # Prepare data for plotting the logistic regression curve
    x_range = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
    y_pred = logistic.predict_proba(x_range)[:, 1]
    
    fig, ax = plt.subplots(figsize=(5, 3))
    for label, marker, color in zip(['conductive', 'non-conductive'], ['+', 'x'], ['blue', 'red']):
        subset = filtered[filtered[label_col] == label]
        ax.scatter(subset[feature_col], subset[label_col], marker=marker, color=color, label=label)
    ax.plot(x_range, y_pred, 'k-', label='Logistic Regression (P=1)')
    ax.set_xlabel(feature_col)
    ax.set_ylabel(label_col)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()
    print(f"Logistic Regression accuracy: {logistic.score(X, y):.3f}")


# import csv data, then print it out (just to double check)
### atm I'm importing from my desktop so it'll give a error for other ppl
data_1 = pd.read_csv(r'C:\Users\kenog\Desktop\Y2 coding\dataset_1.csv')
print(data_1.head(5))


data_1['Yes/No'] = data_1['label'].apply(lambda x: 1.0 if x == 'non-conductive' else 0.0)

### plots for each of them!!!
plot_feature_vs_label(data_1, 'density')
plot_feature_vs_label(data_1, 'vacancy_content')
plot_feature_vs_label(data_1, 'melting_temperature')
plot_feature_vs_label(data_1, 'heat_conductivity')
plot_feature_vs_label(data_1, 'band_gap')  #the feature that shows correlation
plot_feature_vs_label(data_1, 'crystallinity_index')
plot_feature_vs_label(data_1, 'thermal_expansion_coeff')
plot_feature_vs_label(data_1, 'young_modulus')
plot_feature_vs_label(data_1, 'hardness')
plot_feature_vs_label(data_1, 'lattice_parameter')


