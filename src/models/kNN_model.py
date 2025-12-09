        #Code witten by Li Zhen Ong

from __future__ import annotations

from dataclasses import dataclass 
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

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
    
    #import kNN library...?
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

#load data?? or get preprocessed data
# data = pd.read_excel(r"C:\Users\lizhe\Desktop\Python\dataset_1_cleaned.xlsx")
#call helper method?? the def aaryan give
prep = DataPreprocessor(csv_path="data/raw/dataset_1.csv", label_col="label") #put class for processor.??? 2 parameters
X_train_scaled, X_test_scaled, y_train, y_test = prep.process() #takes function process from class above!!

#1. select k value...?by just looping thru a set of values??
k_values = range(1, 21)
crosval_scores = []
#use cross validation?? take many training splits...?
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring='accuracy')
    crosval_scores.append(scores.mean())

#need to find accuracy vs k??
import matplotlib.pyplot as plt


plt.figure(figsize=(8, 5))
plt.plot(k_values, crosval_scores, marker='o')
plt.xlabel('Number of Neighbors (k)')
plt.ylabel('Cross-Validation Accuracy')
plt.title('kNN Hyperparameter Tuning')
plt.grid(True)
plt.show()


# Best k
best_k = k_values[np.argmax(crosval_scores)]
print(f"Best k: {best_k} with accuracy: {max(crosval_scores):.4f}")

# Train final model
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train_scaled, y_train)

# Evaluate
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
print("Starting evaluation...")
y_pred = model.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred, average='binary'))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

#print confusion matrix
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-Conductive', 'Conductive'],
            yticklabels=['Non-Conductive', 'Conductive'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix Visualization')
plt.tight_layout()
plt.show()





#AARYAN'S CODE- CAN DO F1?? but why cannot print..????

# def evaluate_model(model: BaseEstimator, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[float, float, np.ndarray]:
#     """
#     evaluate a trained classifier on test data

#     parameters:
#     ----------
#     model : BaseEstimator
#         trained model with a .predict method
#     X_test : np.ndarray
#         test features
#     y_test : np.ndarray
#         true test labels

#     returns:
#     -------
#     acc : float
#         accuracy score
#     f1 : float
#         weighted F1 score
#     cm : np.ndarray
#         confusion matrix
#     """
#     preds = model.predict(X_test)
#     acc = accuracy_score(y_test, preds)
#     f1 = f1_score(y_test, preds, average="weighted")
#     cm = confusion_matrix(y_test, preds)

#     print("Accuracy:", acc)
#     print("Weighted F1:", f1)
#     print("Confusion Matrix:\n", cm)

#     return acc, f1, cm


# #5. classification?
