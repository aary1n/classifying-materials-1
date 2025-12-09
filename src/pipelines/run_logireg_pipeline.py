### have to add this for LogisticRegression
from sklearn.linear_model import LogisticRegression

#prepare processed data using the processing class (old version!)
prep = DataPreprocessor(csv_path=r"C:\Users\kenog\Desktop\Y2 coding\dataset_1.csv", label_col="label")
X_train, X_test, y_train, y_test = prep.process()

prep_2 = DataPreprocessor(csv_path=r"C:\Users\kenog\Desktop\Y2 coding\dataset_2.csv", label_col="label")
X_train_2, X_test_2, y_train_2, y_test_2 = prep_2.process()


### These codes are irrelevant to model training (they make log_reg predictions without tuning)
"""
           ### for dataset_1
#apply LogisticRegression to data
# the value in "random_state" makes the training pattern replicable (think of a minecraft "seed")
log_reg = LogisticRegression(random_state = 0).fit(X_train, y_train)

'''
#score the prediction accuracy
log_reg.score(X_train, y_train)  #1.0 accuracy
log_reg.score(X_test, y_test)    #1.0 accuracy
'''

          ### for dataset_2
log_reg_2 = LogisticRegression(random_state = 0).fit(X_train_2, y_train_2)
'''
log_reg_2.score(X_train_2, y_train_2)  #0.9829931972789115 accuracy
log_reg_2.score(X_test_2, y_test_2)    #0.9594594594594594 accuracy
#pretty good accuracy?? 
'''

          ###for better comparison: 
#use Aryan's "def evaluate_model" function

#dataset_1
acc, f1, cm = evaluate_model(log_reg, X_test, y_test)
'''
Accuracy: 1.0
Weighted F1: 1.0
Confusion Matrix:
 [[ 92   0]
 [  0 812]]
 '''

#dataset_2
acc, f1, cm = evaluate_model(log_reg_2, X_test_2, y_test_2)
'''
Accuracy: 0.9594594594594594
Weighted F1: 0.9593927199561002
Confusion Matrix:
 [[37  0]
 [ 3 34]]
 '''
"""


          ### now used GridSearchCV to find the best parameters
from sklearn.model_selection import GridSearchCV

#parameters
param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],           # Regularization strength
    'penalty': ['l1', 'l2'],                # Type of regularization
    'solver': ['liblinear'],                # 'liblinear' supports both l1 and l2
    'class_weight':                         # Try no weights, balanced, and custom weights
    [None, 'balanced'] + [{0: 1, 1: w} for w in range(2, 11)]  # Custom weights from x2 to x10   
}

#settings for the "best parameter search"
grid = GridSearchCV(
    estimator=LogisticRegression(max_iter=1000),
    param_grid=param_grid,
    cv=5,                   # 5-fold cross-validation
    scoring='accuracy',     ### scoring on: 'f1', 'accuracy', 'recall', etc.
    n_jobs=-1               # Use all available CPU cores
)

#now trains the model using the best parameters!!
grid.fit(X_train_2, y_train_2)
print("Best parameters:", grid.best_params_)
print("Best cross-validated f1 score:", grid.best_score_)
'''
Best parameters: {'C': 0.01, 'class_weight': {0: 1, 1: 8}, 'penalty': 'l2', 'solver': 'liblinear'}
Best cross-validated accuracy score: 0.9932203389830508
'''
                    ### sensational accuracy score.

#then try estimating the test data
best_log_reg_2 = grid.best_estimator_
y_pred_2 = best_log_reg_2.predict(X_test_2)

          ###use Aryan's "def evaluate_model" function for comparison
acc, f1, cm = evaluate_model(best_log_reg_2, X_test_2, y_test_2)
'''
Accuracy: 0.9594594594594594
Weighted F1: 0.9593927199561002
Confusion Matrix:
 [[37  0]
 [ 3 34]]
'''
           ### same result as non-tuned model lol. I mean it's difficult to make a difference when the previous rsult was quite decent.

          ###adding a learnign curve plot
#have to import : 
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve, StratifiedKFold

# Compute learning curve
train_sizes, train_scores, test_scores = learning_curve(
    estimator=best_log_reg_2,
    X=X_train_2,
    y=y_train_2,
    cv=StratifiedKFold(n_splits=5),
    scoring='accuracy',
    train_sizes=np.linspace(0.02, 1.0, 20)          ###IMPORTAND NOTE: we agreed to compare each models with this np.linspace parameters!
)

          ###plotting function
def plot_learning_curve(
    estimator,
    X,
    y,
    scoring='accuracy',
    cv_splits=5,
    train_sizes=np.linspace(0.05, 1.0, 20),  ###IMPORTAND NOTE: we agreed to compare each models with this np.linspace parameters!
    figsize=(8, 6),
    title=None,
    ylabel=None
):
    """
    Plots a learning curve for the given estimator and metric.
    """
    cv = StratifiedKFold(n_splits=cv_splits)
    train_sizes, train_scores, test_scores = learning_curve(
        estimator=estimator,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        train_sizes=train_sizes
    )
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    plt.figure(figsize=figsize)
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
    plt.plot(train_sizes, test_mean, 'o-', color='green', label='Validation Score')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, color='blue')
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.2, color='green')
    plt.title(title if title else f'Learning Curve ({scoring.title()} vs Training Size)')
    plt.xlabel('Training Set Size')
    plt.ylabel(ylabel if ylabel else scoring.title())
    plt.ylim(0.65, 1)
    plt.legend(loc='best')
    plt.grid(True)
    plt.show()

    return train_sizes, test_mean, train_mean, test_scores, train_scores


          ###calling the plotting function
plot_learning_curve(
    estimator=LogisticRegression(max_iter=1000, random_state=0),
    X=X_train_2,
    y=y_train_2,
    scoring='accuracy',
    title='Learning Curve (Accuracy vs Training Size) - Logistic Regression'

)


          ###below, directly from Vanessa's code (we all shared it)
# ---------------------------------------------------------
# STEP 10 — Determine min datapoints for ≥ 70% accuracy
# ---------------------------------------------------------

required_accuracy = 0.7
min_samples_for_70 = None

for samples, score in zip(train_sizes, test_mean):
    if score >= required_accuracy:
        min_samples_for_70 = int(samples)
        break

print("\n=== DATA REQUIREMENT ANALYSIS ===")
if min_samples_for_70 is not None:
    print(f"Minimum datapoints required for 70% accuracy: {min_samples_for_70}")
else:
    print("Model did not reach 70% accuracy with available training sizes.")

          ###final result for task 2
'''
=== DATA REQUIREMENT ANALYSIS ===
Minimum datapoints required for 70% accuracy: 16
'''
