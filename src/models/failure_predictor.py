import xgboost as xgb
import joblib
import os

class FailurePredictor:
    """
    Wrapper for XGBoost algorithm targeting the binary classification of impending failure windows.
    """
    def __init__(self, n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42):
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            eval_metric='auc'
        )
        
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
        
    def predict(self, X):
        return self.model.predict(X)
        
    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]
        
    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        
    @classmethod
    def load(cls, filepath):
        instance = cls()
        instance.model = joblib.load(filepath)
        return instance
