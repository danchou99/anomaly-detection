import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

class DataPreprocessor:
    """
    Handles missing values and standard scaling of numerical sensor features.
    """
    def __init__(self, features_to_scale):
        self.features_to_scale = features_to_scale
        self.scaler = StandardScaler()
        
    def fit(self, df):
        # We assume missing values are dropped or forward-filled before fitting
        self.scaler.fit(df[self.features_to_scale])
        return self
        
    def transform(self, df):
        df_scaled = df.copy()
        
        # Robust handling of missing data during streaming
        if df_scaled[self.features_to_scale].isnull().values.any():
            df_scaled[self.features_to_scale] = df_scaled[self.features_to_scale].ffill().bfill()
            
        df_scaled[self.features_to_scale] = self.scaler.transform(df_scaled[self.features_to_scale])
        return df_scaled
        
    def fit_transform(self, df):
        self.fit(df)
        return self.transform(df)
        
    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        
    @classmethod
    def load(cls, filepath):
        return joblib.load(filepath)
