import os
import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score

from src.generator.data_generator import PredictiveMaintenanceDataGenerator
from src.features.preprocessing import DataPreprocessor
from src.features.feature_engineering import FeatureEngineer
from src.models.anomaly_detector import AnomalyDetector
from src.models.failure_predictor import FailurePredictor

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    print("Loading configuration...")
    config = load_config('configs/config.yaml')
    
    # 1. Generate synthetic data
    print("Generating synthetic dataset...")
    generator = PredictiveMaintenanceDataGenerator(
        n_machines=30, # Generates a solid dataset for training
        failure_window=config['data']['seq_length']
    )
    df_raw = generator.generate()
    
    # Simulate a split by machine_id to prevent data leakage across time for the same machine
    machines = df_raw['machine_id'].unique()
    train_machines, test_machines = train_test_split(machines, test_size=0.2, random_state=42)
    
    df_train = df_raw[df_raw['machine_id'].isin(train_machines)].copy()
    df_test = df_raw[df_raw['machine_id'].isin(test_machines)].copy()
    print(f"Train size: {len(df_train)} rows. Test size: {len(df_test)} rows.")
    
    # 2. Preprocessing
    print("Fitting DataPreprocessor...")
    preprocessor = DataPreprocessor(features_to_scale=config['data']['features'])
    df_train_scaled = preprocessor.fit_transform(df_train)
    df_test_scaled = preprocessor.transform(df_test)
    
    # 3. Feature Engineering
    print("Applying Feature Engineering...")
    feature_eng = FeatureEngineer(
        rolling_windows=config['features']['rolling_windows'],
        lags=config['features']['lags'],
        features=config['data']['features']
    )
    df_train_eng = feature_eng.create_features(df_train_scaled)
    df_test_eng = feature_eng.create_features(df_test_scaled)
    
    # Drop non-feature columns
    drop_cols = ['machine_id', 'timestamp', 'step', 'anomaly', 'failure_risk']
    features = [c for c in df_train_eng.columns if c not in drop_cols]
    
    X_train = df_train_eng[features]
    y_anomaly_train = df_train_eng['anomaly']
    y_failure_train = df_train_eng['failure_risk']
    
    X_test = df_test_eng[features]
    y_anomaly_test = df_test_eng['anomaly']
    y_failure_test = df_test_eng['failure_risk']
    
    # 4. Train Anomaly Detector
    print("Training Anomaly Detector...")
    # We train on the full training set with a specified contamination rate.
    contamination = config['models']['anomaly_detector']['contamination']
    anomaly_model = AnomalyDetector(contamination=contamination)
    anomaly_model.fit(X_train)
    
    # 5. Train Failure Predictor
    print("Training Failure Predictor...")
    failure_model = FailurePredictor(
        n_estimators=config['models']['failure_predictor']['n_estimators'],
        max_depth=config['models']['failure_predictor']['max_depth'],
        learning_rate=config['models']['failure_predictor']['learning_rate']
    )
    failure_model.fit(X_train, y_failure_train)
    
    # 6. Evaluation
    print("--- Evaluation ---")
    
    # Evaluate Anomaly Detection
    anomaly_preds = anomaly_model.predict(X_test)
    print("Anomaly Detection Performance:")
    print(classification_report(y_anomaly_test, anomaly_preds))
    
    # Evaluate Failure Prediction
    failure_probs = failure_model.predict_proba(X_test)
    failure_preds = failure_model.predict(X_test)
    auc = roc_auc_score(y_failure_test, failure_probs)
    pr_auc = average_precision_score(y_failure_test, failure_probs)
    print("Failure Risk Prediction Performance:")
    print(f"ROC AUC: {auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    print(classification_report(y_failure_test, failure_preds))
    
    # 7. Save Artifacts
    print("Saving Models and Preprocessors into artifacts/...")
    preprocessor.save('artifacts/preprocessor.joblib')
    anomaly_model.save('artifacts/anomaly_model.joblib')
    failure_model.save('artifacts/failure_model.joblib')
    print("Training Pipeline Complete!")

if __name__ == '__main__':
    main()
