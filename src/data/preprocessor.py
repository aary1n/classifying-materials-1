# src/data/preprocessor.py

from __future__ import annotations

from dataclasses import dataclass 
from typing import Tuple, Optional, List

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
    scale: bool = True # NEW: whether to StandardScale X or not

    # fitted objects
    scaler: Optional[StandardScaler] = None
    label_encoder: Optional[LabelEncoder] = None
    imputer: Optional[SimpleImputer] = None
    feature_names_: Optional[List[str]] = None  # NEW

    def load(self) -> pd.DataFrame:
        # load the csv into a pandas dataframe
        return pd.read_csv(self.csv_path)
    
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        # drop rows with any missing values first
        if self.dropna:
            df = df.dropna(axis=0)

        # ensure we have a proper copy before mutating
        df = df.copy()

        # always clean the label column by treating it as string
        if self.label_col in df.columns:
            df[self.label_col] = (
                df[self.label_col]
                .astype(str)
                .str.strip()
                .str.replace("\\", "", regex=False)
                .str.replace("}", "", regex=False)
            )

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

        # store feature names
        self.feature_names_ = X.columns.to_list()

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

        if self.scale:
            # scale for non-tree models
            self.scaler = StandardScaler()
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)
        else:
            self.scaler = None  # tree models don't need scaling

        return X_train, X_test, y_train, y_test

    def process(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

        df = self.load()
        df = self.clean(df)
        return self.split_encode_scale(df)