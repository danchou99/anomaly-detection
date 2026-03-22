import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, BackgroundTasks
from typing import List
import logging
from contextlib import asynccontextmanager

from src.api.schemas import SensorReading, BatchSensorReading, PredictionResponse, BatchPredictionResponse
from src.models.pipeline import MLPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables to hold models and config
pipeline = None
config = {}

def load_config():
    with open('configs/config.yaml', 'r') as f:
        return yaml.safe_load(f)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, config
    logger.info("Loading configuration...")
    try:
        config = load_config()
        logger.info("Loading ML Pipeline...")
        pipeline = MLPipeline(
            preprocessor_path='artifacts/preprocessor.joblib',
            anomaly_model_path='artifacts/anomaly_model.joblib',
            failure_model_path='artifacts/failure_model.joblib'
        )
        logger.info("Models loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load models. Make sure you run src/train.py first! Error: {str(e)}")
    yield
    # Clean up resources if necessary
    logger.info("Shutting down API...")

app = FastAPI(title="Predictive Maintenance API", version="1.0.0", lifespan=lifespan)

def check_drift_and_retrain(df: pd.DataFrame):
    """
    Stub for drift monitoring and retraining trigger.
    In a real system, this would push metrics to Prometheus/Grafana or EvidentlyAI.
    """
    if df.empty:
        return
        
    logger.info(f"Monitoring hook: Analyzed {len(df)} new records for data drift.")
    # E.g., if mean temperature shifts significantly, trigger retraining
    mean_temp = df['temperature'].mean()
    if mean_temp > 75.0:  # arbitrary drift threshold for demonstration
        logger.warning(f"Data Drift detected! Mean temp {mean_temp:.2f} too high.")
        logger.info("Retraining Job conceptually submitted to orchestrator (e.g. Airflow).")

def get_severity(fail_prob: float) -> str:
    if fail_prob >= config.get('thresholds', {}).get('failure_probability_critical', 0.8):
        return "CRITICAL"
    elif fail_prob >= config.get('thresholds', {}).get('failure_probability_warning', 0.5):
        return "WARNING"
    return "NORMAL"

def get_alert_decision(anomaly_label: int, fail_prob: float) -> bool:
    is_critical = fail_prob >= config.get('thresholds', {}).get('failure_probability_critical', 0.8)
    # We alert either if the anomaly detector flags a hard structural break, or if failure risk is critical.
    return bool(anomaly_label == 1 or is_critical)

def process_predictions(df: pd.DataFrame) -> List[PredictionResponse]:
    # Run pipeline
    results = pipeline.predict(df)
    
    responses = []
    for idx, row in results.iterrows():
        fail_prob = float(row['failure_probability'])
        anom_label = int(row['anomaly_label'])
        anom_score = float(row['anomaly_score'])
        
        severity = get_severity(fail_prob)
        alert = get_alert_decision(anom_label, fail_prob)
        
        responses.append(PredictionResponse(
            machine_id=int(df.iloc[idx]['machine_id']),
            anomaly_score=anom_score,
            anomaly_label=anom_label,
            failure_probability=fail_prob,
            severity_level=severity,
            alert_decision=alert
        ))
    return responses

@app.get("/health")
def health_check():
    status = "healthy" if pipeline is not None else "degraded (models not loaded)"
    return {"status": status, "models_loaded": pipeline is not None}

@app.post("/predict/anomaly", response_model=PredictionResponse)
def predict_anomaly(reading: SensorReading, background_tasks: BackgroundTasks):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Train the models first using src/train.py")
        
    df = pd.DataFrame([reading.model_dump()])
    background_tasks.add_task(check_drift_and_retrain, df)
    
    responses = process_predictions(df)
    return responses[0]

@app.post("/predict/failure-risk", response_model=PredictionResponse)
def predict_failure_risk(reading: SensorReading, background_tasks: BackgroundTasks):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Train the models first using src/train.py")
        
    df = pd.DataFrame([reading.model_dump()])
    background_tasks.add_task(check_drift_and_retrain, df)
    
    responses = process_predictions(df)
    return responses[0]

@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(batch: BatchSensorReading, background_tasks: BackgroundTasks):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Train the models first using src/train.py")
        
    df = pd.DataFrame([r.model_dump() for r in batch.readings])
    background_tasks.add_task(check_drift_and_retrain, df)
    
    responses = process_predictions(df)
    return BatchPredictionResponse(predictions=responses)
