import pandas as pd
from typing import Dict, Any

from src.features.preprocessing import DataPreprocessor
from src.features.feature_engineering import FeatureEngineer
from src.models.anomaly_detector import AnomalyDetector
from src.models.failure_predictor import FailurePredictor

class MLPipeline:
    """
    Unified Inference pipeline bridging the scaler, feature engineer, 
    and both ML models (Anomaly and Failure risk) for production serving.
    """
    def __init__(self, preprocessor_path, anomaly_model_path, failure_model_path):
        self.preprocessor = DataPreprocessor.load(preprocessor_path)
        self.feature_engineer = FeatureEngineer()  # Uses defaults configuration for now
        self.anomaly_detector = AnomalyDetector.load(anomaly_model_path)
        self.failure_predictor = FailurePredictor.load(failure_model_path)
        
    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # We assume df has 'machine_id' and features
        # If no machine_id, we inject a dummy one for processing sequential logic
        if 'machine_id' not in df.columns:
            df['machine_id'] = 1
            
        scaled_df = self.preprocessor.transform(df)
        engineered_df = self.feature_engineer.create_features(scaled_df)
        
        # Drop target identifiers to leave purely predictive features
        drop_cols = ['machine_id', 'timestamp', 'step', 'anomaly', 'failure_risk']
        features = [c for c in engineered_df.columns if c not in drop_cols]
        return engineered_df[features]

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs the full inference pipeline returning predictive scores.
        """
        X = self._prepare_features(df)
        
        anomaly_score = self.anomaly_detector.decision_function(X)
        anomaly_label = self.anomaly_detector.predict(X)
        failure_prob = self.failure_predictor.predict_proba(X)
        
        results = pd.DataFrame({
            'anomaly_score': anomaly_score,
            'anomaly_label': anomaly_label,
            'failure_probability': failure_prob
        })
        return results
