from pydantic import BaseModel
from typing import List

class SensorReading(BaseModel):
    machine_id: int
    temperature: float
    vibration: float
    pressure: float
    rpm: float
    current: float
    voltage: float
    
class BatchSensorReading(BaseModel):
    readings: List[SensorReading]

class PredictionResponse(BaseModel):
    machine_id: int
    anomaly_score: float
    anomaly_label: int
    failure_probability: float
    severity_level: str
    alert_decision: bool
    
class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
