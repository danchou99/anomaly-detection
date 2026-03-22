from sklearn.ensemble import IsolationForest
import joblib
import os

class AnomalyDetector:
    """
    Wrapper for sklearn's IsolationForest to detect point anomalies in multivariate time-series data.
    """
    def __init__(self, contamination=0.05, n_estimators=100, random_state=42):
        self.model = IsolationForest(
            contamination=contamination, 
            n_estimators=n_estimators, 
            random_state=random_state,
            n_jobs=-1
        )
        
    def fit(self, X):
        self.model.fit(X)
        return self
        
    def predict(self, X):
        # IsolationForest returns 1 for inliers, -1 for outliers.
        # We want 1 for anomaly, 0 for normal.
        preds = self.model.predict(X)
        return (preds == -1).astype(int)
        
    def decision_function(self, X):
        # Lower means more anomalous in sklearn. Let's invert it so higher = more anomalous.
        # This makes it easier to set a threshold from 0 to 1 if scaled.
        return -self.model.decision_function(X)
        
    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        
    @classmethod
    def load(cls, filepath):
        instance = cls()
        instance.model = joblib.load(filepath)
        return instance
