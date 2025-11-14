from __future__ import annotations

from dataclasses import dataclass 
from typing import Tuple, Optional

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import numpy as np

@dataclass
class DataPreprocessor:

    # constructor variables 
    csv_path: str # file-path to the dataset we want to preprocess
    label_col: str # target labels
    test_size: float = 0 # how much of the data set to allocate to the test set
    random_state: int = 0 # to ensure reproducibility 
    dropna: bool = True # drop rows with missing values or not

    # fitted objects
    scaler: Optional[StandardScaler] = None
    label_encoder: Optional[LabelEncoder] = None

    def load(self) -> pd.DataFrame:
        # load the csv into a pandas dataframe
        df = pd.read_csv(self.csv_path)
        return df
    
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        # drop rows with any missing values
        if self.dropna:
            df = df.dropna(axis=0)
        # add imputation??
        return df 
    
    # pre-processing pipeline: load --> clean --> encode labels --> split --> scale.
