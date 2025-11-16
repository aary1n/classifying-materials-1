from sklearn.pipeline import Pipeline 
from __future__ import annotations
from dataclasses import dataclass 
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

@dataclass
class DataPreprocessor2:
    csv_path: str
    label_col: str
    test_size: float = 0.2
    random_state: int = 42
    dropna: bool = True

    def load(self) -> pd.DataFrame:
        return pd.read_csv(self.csv_path)

    def save_data(self, df: pd.DataFrame, output_path: str) -> None:
        '''Saves cleaned dataframe to path specified by user as a CSV file
        df = DataFrame to be saved
        output_path = where the file will be written 
        '''
        df.to_csv(output_path, index=False) #name the file when writing the file path
        return

    def preprocess_pipeline(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Define preprocessing pipeline
        pipeline = Pipeline([
            ('clean', SimpleImputer(strategy='median') if not self.dropna else 'passthrough'),
            ('scaler', StandardScaler())
        ])

        # Separating features and labels
        X = df.drop(columns=[self.label_col])
        y = df[self.label_col]

        # Encode labels
        label_encoder = LabelEncoder()
        y_enc = label_encoder.fit_transform(y)

        # Apply pipeline to features
        X_processed = pipeline.fit_transform(X)

        # Split data into training and test sets
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y_enc, test_size=self.test_size, random_state=self.random_state, stratify=y_enc
        )

        return X_train, X_test, y_train, y_test
