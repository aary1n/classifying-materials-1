        ### uses the old version of data processor class ###
from __future__ import annotations
from dataclasses import dataclass 
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import learning_curve, StratifiedKFold


         ''' uses the old version of data processor class '''
@dataclass
class DataPreprocessor:

    # in scripts we can just do
    # prep = DataPreprocessor(csv_path="...", label_col="label")
    # X_train, X_test, y_train, y_test = prep.process()

    # constructor variables 
    csv_path: str # file-path to the dataset we want to preprocess
    label_col: str # target labels
    test_size: float = 0.2 # how much of the data set to allocate to the test set
    random_state: int = 42 # seed to initialise a pseudo-random number generator. think minecraft seed lol
    dropna: bool = True # drop rows with missing values or not. will add imputation for = False?

    # fitted objects
    scaler: Optional[StandardScaler] = None
    label_encoder: Optional[LabelEncoder] = None
    imputer: Optional[SimpleImputer] = None

    def load(self) -> pd.DataFrame:
        # load the csv into a pandas dataframe
        return pd.read_csv(self.csv_path)
    
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        # drop rows with any missing values
        if self.dropna:
            return df.dropna(axis=0)
        return df 

    def save_cleaned_data(self, X_train_scaled: np.ndarray, X_test_scaled: np.ndarray, y_train: np.ndarray, y_test: np.ndarray, output_path: str) -> None:
        """
        Saves the processed numpy arrays to a.npz file.
        These can be accessed using a np.load(file_path: str)
        """
        np.savez(output_path, X_train_scaled=X_train_scaled, X_test_scaled=X_test_scaled, y_train=y_train, y_test=y_test)
        
    
    # pre-processing pipeline: load --> clean --> encode labels --> split --> scale.

    def split_encode_scale(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = df.drop(columns=[self.label_col])
        y = df[self.label_col]

        # encode labels
        self.label_encoder = LabelEncoder()
        y_enc = self.label_encoder.fit_transform(y)

        # train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_enc, test_size=self.test_size, random_state=self.random_state, stratify=y_enc
        )

        # impute numeric 
        self.imputer = SimpleImputer(strategy="median")
        X_train = self.imputer.fit_transform(X_train)
        X_test = self.imputer.transform(X_test)

        # scale for non-tree models
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test

    def process(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

        df = self.load()
        df = self.clean(df)
        return self.split_encode_scale(df)



#prepare processed data using the processing class (old version!)
prep = DataPreprocessor("data/raw/dataset_1.csv", label_col="label")
X_train, X_test, y_train, y_test = prep.process()

prep_2 = DataPreprocessor(csv_path=r"C:\Users\kenog\Desktop\Y2 coding\dataset_2.csv", label_col="label")
X_train_2, X_test_2, y_train_2, y_test_2 = prep_2.process()
'''--------------------------------------------------------------------------------------------------------------------------'''

          '''Below codes are for feature parameter importance for dataset_1'''

           ### for dataset_1
#apply LogisticRegression to data
# the value in "random_state" makes the training pattern replicable (think of a minecraft "seed")
log_reg = LogisticRegression(random_state = 0).fit(X_train, y_train)

'''
#score the prediction accuracy
log_reg.score(X_train, y_train)  #1.0 accuracy
log_reg.score(X_test, y_test)    #1.0 accuracy
'''


      ### finally plots the feature importance plot for dataset_1
import seaborn as sns
import matplotlib.pyplot as plt
df = pd.read_csv(r"C:\Users\kenog\Desktop\Y2 coding\dataset_1.csv")
feature_names = df.drop(columns=['label']).columns.tolist()

# Get feature importances from absolute value of coefficients
importances = np.abs(log_reg.coef_[0])


# Sort features by importance (optional, but recommended)
indices = np.argsort(importances)[::-1]
importances = importances[indices]
feature_names = np.array(feature_names)[indices]

# Plot
plt.figure(figsize=(12, 6))
sns.barplot(x=importances, y=feature_names, orient="h")
plt.title("Feature Importance — Logistic Regression (Dataset 1)")
plt.xlabel("Absolute Coefficient Value")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

'''----------------------------------------------------------------------------------------------------------------------------------'''

      '''Below codes for confusion matrix'''

        ###use Aaryan's "def evaluate_model" function
from __future__ import annotations

from typing import Tuple, Any
import numpy as np

from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Using the in-notebook DataPreprocessor class (no external import)

def evaluate_model(model: BaseEstimator, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """
    evaluate a trained classifier on test data

    parameters:
    ----------
    model : BaseEstimator
        trained model with a .predict method
    X_test : np.ndarray
        test features
    y_test : np.ndarray
        true test labels

    returns:
    -------
    acc : float
        accuracy score
    f1 : float
        weighted F1 score
    cm : np.ndarray
        confusion matrix
    """
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")
    cm = confusion_matrix(y_test, preds)

    print("Accuracy:", acc)
    print("Weighted F1:", f1)
    print("Confusion Matrix:\n", cm)

    return acc, f1, cm


      ### first train for dataset_2 normally, and another using GridSearch
log_reg_2 = LogisticRegression(random_state = 0).fit(X_train_2, y_train_2)

###GridSearchCV to find the best parameters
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


#use the above function to evaluate dataset_1
acc, f1, cm = evaluate_model(log_reg, X_test, y_test)
'''
Accuracy: 1.0
Weighted F1: 1.0
Confusion Matrix:
 [[ 92   0]
 [  0 812]]
 '''

#use the above function to evaluate dataset_2
acc, f1, cm = evaluate_model(log_reg_2, X_test_2, y_test_2)
'''
Accuracy: 0.9594594594594594
Weighted F1: 0.9593927199561002
Confusion Matrix:
 [[37  0]
 [ 3 34]]
 '''

#use the above function to evaluate dataset_2, using the parameters from GridSearch
acc, f1, cm = evaluate_model(best_log_reg_2, X_test_2, y_test_2)
'''
Accuracy: 0.9594594594594594
Weighted F1: 0.9593927199561002
Confusion Matrix:
 [[37  0]
 [ 3 34]]
'''

      ###now plot each of them, respectively
ConfusionMatrixDisplay.from_estimator(log_reg, X_test, y_test, cmap='Blues')
plt.title("Log_reg - dataset_1")
plt.show()

ConfusionMatrixDisplay.from_estimator(log_reg_2, X_test_2, y_test_2, cmap='Blues')
plt.title("Log_reg - dataset_2")
plt.show()

ConfusionMatrixDisplay.from_estimator(best_log_reg_2, X_test_2, y_test_2, cmap='Blues')
plt.title("Best_Log_reg - dataset_2")
plt.show()

'''---------------------------------------------------------------------------------------------------------------'''

      '''Below codes are for learning curve plot'''

from sklearn.model_selection import learning_curve, StratifiedKFold
### Compute learning curve
train_sizes, train_scores, test_scores = learning_curve(
    estimator=best_log_reg_2,
    X=X_train_2,
    y=y_train_2,
    cv=StratifiedKFold(n_splits=5),
    scoring='accuracy',
    train_sizes=np.linspace(0.02, 1.0, 20)
)

###function to plot the learning curve
def plot_learning_curve(
    estimator,
    X,
    y,
    scoring='accuracy',
    cv_splits=5,
    train_sizes=np.linspace(0.05, 1.0, 20),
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

### call the learning curve plot function
plot_learning_curve(
    estimator=LogisticRegression(max_iter=1000, random_state=0),
    X=X_train_2,
    y=y_train_2,
    scoring='accuracy',
    title='Learning Curve (Accuracy vs Training Size) - Logistic Regression'
)

'''---------------------------------------------------------------------------------------------------------------------'''

'Determine min datapoints for ≥ 70% accuracy, using the best_log_reg_2 model for dataset_2'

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

'''Final results:
=== DATA REQUIREMENT ANALYSIS ===
Minimum datapoints required for 70% accuracy: 16
'''
