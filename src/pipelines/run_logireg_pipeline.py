### have to add this for LogisticRegression
from sklearn.linear_model import LogisticRegression

#prepare processed data using the processing class


### for dataset_1
prep = DataPreprocessor(csv_path=r"C:\Users\kenog\Desktop\Y2 coding\dataset_1.csv", label_col="label")
X_train, X_test, y_train, y_test = prep.process()

#apply LogisticRegression to data
# the value in "random_state" makes the training pattern replicable (think of a minecraft "seed")
log_reg = LogisticRegression(random_state = 0).fit(X_train, y_train)

'''
#score the prediction accuracy
log_reg.score(X_train, y_train)  #1.0 accuracy
log_reg.score(X_test, y_test)    #1.0 accuracy
'''

###for dataset_2 (same procedure)
prep_2 = DataPreprocessor(csv_path=r"C:\Users\kenog\Desktop\Y2 coding\dataset_2.csv", label_col="label")
X_train_2, X_test_2, y_train_2, y_test_2 = prep_2.process()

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

          ###now used GridSearchCV to find the best parameters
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
    scoring='f1',           ### scoring on: 'f1', 'accuracy', 'recall', etc.
    n_jobs=-1               # Use all available CPU cores
)

#now trains the model using the best parameters!!
grid.fit(X_train_2, y_train_2)
print("Best parameters:", grid.best_params_)
print("Best cross-validated f1 score:", grid.best_score_)
# Best parameters: {'C': 0.01, 'class_weight': {0: 1, 1: 8}, 'penalty': 'l2', 'solver': 'liblinear'}
# Best cross-validated f1 score: 0.9931013975617009
                    ### sensational f1 score.

#then try estimating the test data
best_log_reg_2 = grid.best_estimator_
y_pred_2 = best_log_reg_2.predict(X_test_2)

acc, f1, cm = evaluate_model(best_log_reg_2, X_test_2, y_test_2)
'''
Accuracy: 0.9594594594594594
Weighted F1: 0.9593927199561002
Confusion Matrix:
 [[37  0]
 [ 3 34]]
'''
                    ### same result lol. I mean it's difficult to make a difference when the previous rsult was quite decent.

