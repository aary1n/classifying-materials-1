### have to add this for LogisticRegression
from sklearn.linear_model import LogisticRegression

#prepare processed data using the processing class


### for dataset_1
prep = DataPreprocessor(csv_path=r"C:\Users\kenog\Desktop\Y2 coding\dataset_1.csv", label_col="label")
X_train, X_test, y_train, y_test = prep.process()

#apply LogisticRegression to data
# the value in "random_state" makes the training pattern replicable (think of a minecraft "seed")
log_reg = LogisticRegression(random_state = 0).fit(X_train, y_train)

#score the prediction accuracy
log_reg.score(X_train, y_train)  #1.0 accuracy
log_reg.score(X_test, y_test)    #1.0 accuracy


###for dataset_2 (same procedure)
prep_2 = DataPreprocessor(csv_path=r"C:\Users\kenog\Desktop\Y2 coding\dataset_2.csv", label_col="label")
X_train_2, X_test_2, y_train_2, y_test_2 = prep_2.process()

log_reg_2 = LogisticRegression(random_state = 0).fit(X_train_2, y_train_2)

log_reg_2.score(X_train_2, y_train_2)  #0.9829931972789115 accuracy
log_reg_2.score(X_test_2, y_test_2)    #0.9594594594594594 accuracy
#pretty good accuracy?? 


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

