from src.data.preprocessor import DataPreprocessor
from sklearn.model_selection import train_test_split, learning_curve, GridSearchCV
from sklearn.inspection import permutation_importance
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from src.pipelines.base_pipeline import evaluate_model
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt



#-----------------------------------------------------------
#SVM for Dataset_1
#-----------------------------------------------------------

# Dataset_1 Pre=Processing
prep_Dataset_1 = DataPreprocessor(csv_path='dataset_1.csv', label_col='label') #Creating DataPreprocessor Class for Dataset 1
X_train_D1, X_test_D1, y_train_D1, y_test_D1 = prep_Dataset_1.process()        # Running the Load->Clean->split_encode_scale treatment and assigning it to 4 np arrays

#Optimising the hyperparameters C, gamma and kernel of SVM for Dataset 1
clf_D1 = GridSearchCV( SVC(),{
    'C':[0.001,0.01,0.1,1,10,100,1000],
    'gamma':[0.001,0.01,0.1,1,10,100,1000],
    'kernel':['linear','rbf','poly']
},
scoring= {                                  #Asking GridSearchCV to fetch all the relevant metrics
    'precision':'precision',
    'accuracy':'accuracy',
    'recall':'recall',                      # cv stands for cross-validations(k-folds). We run 5
    'f1':'f1'                               #n_jobs is just so the process runs on all cores on the CPU                   
}, refit='f1', cv=5, n_jobs=-1)             #refit = 'f1' means telling it to look for best f1 score amongst the models

clf_D1.fit(X_train_D1,y_train_D1)           #Fit to our training set

D1_results_df = pd.DataFrame(clf_D1.cv_results_)    #Appending all our information on clf_D2 to a dataframe for readability
keep = [
    'mean_fit_time', 'mean_score_time',	
    'param_C','param_gamma','param_kernel', 
    'mean_test_precision','mean_test_accuracy',
    'mean_test_recall','mean_test_f1',
    'rank_test_f1'
    ]
D1_results_df = D1_results_df[keep].sort_values('rank_test_f1', ascending=True).reset_index(drop=True) # Returns dataframe with the most important metrics     

#Quantifying our metrics to a confusion matrix
D1_optimised_model = clf_D1.best_estimator_
print(D1_optimised_model.get_params())                  #printing the params of the best model our clf_D1 yielded
D1_acc, D1_f1, D1_cm = evaluate_model(D1_optimised_model, X_test_D1,y_test_D1)

ConfusionMatrixDisplay.from_estimator(D1_optimised_model, X_test_D1, y_test_D1, cmap='Blues') #Create a better plot for Confusion Matrix

#Feature Importance plot
'''
So rbf doesn't have 'coefficients' per say like a linear kernel would.
However, we can do a neat trick using permutation_importance()
It scores our model on the processed dataset 2 as normal then it shuffles
a feature (e.g feature_1) and trains the exact same model on that data
The difference in their scores gives us measure of how important that feature was
via the difference in scores.
'''
perm_importance = permutation_importance(
    D1_optimised_model, X_test_D1, y_test_D1, 
    n_repeats=10, random_state=42, scoring='f1'
)

# Plot feature importance
import matplotlib.pyplot as plt
features = [f'feature_{i+1}' for i in range(X_test_D1.shape[1])]
sorted_idx = perm_importance.importances_mean.argsort()

plt.barh(range(len(sorted_idx)), perm_importance.importances_mean[sorted_idx])
plt.yticks(range(len(sorted_idx)), [features[i] for i in sorted_idx])
plt.xlabel('Permutation Importance')
plt.title('Feature Importance (Dataset 1)')
plt.tight_layout()
plt.show()

# Also added the numerical values just so we can see the actual values
print("Permutation importances:")
for i, imp in enumerate(perm_importance.importances_mean):
    print(f"  feature_{i+1}: {imp:.4f} ± {perm_importance.importances_std[i]:.4f}")

#-----------------------------------------------------------
#SVM for Dataset_2
#-----------------------------------------------------------

#Dataset 2 requires a different treatment in Pre-processing due to already being scaled and encoded
prep_Dataset_2 = DataPreprocessor(csv_path='dataset_2.csv', label_col='label')
D2_df =prep_Dataset_2.load()            #loading csv into a dataframe

D2_df = prep_Dataset_2.clean(D2_df)     #dropping rows with blanks
X=D2_df.drop(columns=['label'])         #Preprocessor has the test/train split tied to the split_encode_scale functiion. But dataset_2 is already scaled and encoded
y=D2_df['label']                        # so we manually train_test_split from sklearn

X_train_D2, X_test_D2, y_train_D2,y_test_D2 = train_test_split(X,y, test_size=0.2, random_state=43, stratify=y)

#Optimising the hyperparameters for Dataset 2
clf_D2 = GridSearchCV( SVC(),{
    'C':[0.001,0.01,0.1,1,10,100,1000],
    'gamma':[0.001,0.01,0.1,1,10,100,1000],
    'kernel':['linear','rbf','poly']
},
scoring= {
    'precision':'precision',
    'accuracy':'accuracy',
    'recall':'recall',
    'f1':'f1'
}, refit='f1', cv=5, n_jobs=-1)

clf_D2.fit(X_train_D2,y_train_D2)

D2_results_df = pd.DataFrame(clf_D2.cv_results_)        #saving all the important metrics to a dataframe
keep = [                                                #Same as for dataset 1 mostly
    'mean_fit_time', 'mean_score_time',
    'param_C','param_gamma','param_kernel',
    'mean_test_precision','mean_test_accuracy',
    'mean_test_recall','mean_test_f1',
    'rank_test_f1'
    ]
D2_results_df = D2_results_df[keep].sort_values('rank_test_f1', ascending=True).reset_index(drop=True)


#Quantifying our metrics to a confusion matrix
D2_optimised_model = clf_D2.best_estimator_
print(D2_optimised_model.get_params())
D2_acc, D2_f1, D2_cm = evaluate_model(D2_optimised_model, X_test_D2,y_test_D2)

ConfusionMatrixDisplay.from_estimator(D2_optimised_model, X_test_D2, y_test_D2, cmap='Blues') #Create a better plot for Confusion Matrix

#Creating a Feature Importance Chart for Dataset 2

perm_importance = permutation_importance(
    D2_optimised_model, X_test_D2, y_test_D2, 
    n_repeats=10, random_state=42, scoring='f1'
)

# Plotting feature importance
features = [f'feature_{i+1}' for i in range(X_test_D2.shape[1])]
sorted_idx = perm_importance.importances_mean.argsort()

plt.barh(range(len(sorted_idx)), perm_importance.importances_mean[sorted_idx])
plt.yticks(range(len(sorted_idx)), [features[i] for i in sorted_idx])
plt.xlabel('Permutation Importance')
plt.title('Feature Importance (RBF SVM)')
plt.tight_layout()
plt.show()

#Also the actual numerical values
print("Permutation importances:")
for i, imp in enumerate(perm_importance.importances_mean):
    print(f"  feature_{i+1}: {imp:.4f} ± {perm_importance.importances_std[i]:.4f}")


#-----------------------------------------------------------
#Creating the additional learning curve graph for Dataset 2
#-----------------------------------------------------------

from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt
import numpy as np

#learning curve for D2 best estimator
train_sizes, train_scores, val_scores = learning_curve(
    estimator=D2_optimised_model,
    X=X_train_D2,
    y=y_train_D2,
    train_sizes=np.linspace(0.1, 1.0, 10),  # 10 points from 10% to 100% of training data
    cv=5,  # 5-fold cross-validation
    scoring='accuracy',
    n_jobs=-1,
    random_state=42
)

# Calculate mean and std
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)
val_std = np.std(val_scores, axis=1)

# Plot learning curve
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, 'o-', color='r', label='Accuracy score')
plt.plot(train_sizes, val_mean, 'o-', color='g', label='Cross-validation score')

# Add shaded regions for std deviation (Remember each point is a mean after undergoing 5-fold cross validation process)
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='r')
plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='g')

plt.xlabel('Training Set Size', fontsize=12)
plt.ylabel('F1 Score', fontsize=12)
plt.title(f'Learning Curve - SVM (Dataset 2)\nBest params: {clf_D2.best_params_}', fontsize=14)
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.ylim([0.0, 1.05])
plt.tight_layout()
plt.show()

# Print summary
print(f"Final training score: {train_mean[-1]:.4f} (+/- {train_std[-1]:.4f})")
print(f"Final CV score: {val_mean[-1]:.4f} (+/- {val_std[-1]:.4f})")
