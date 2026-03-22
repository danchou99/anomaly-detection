# Predictive Maintenance Anomaly Forecasting

An end-to-end Machine Learning portfolio project that detects anomalies and forecasts machine failures from multivariate sensor time-series data. 

Built with **Python**, **FastAPI**, **scikit-learn**, and **XGBoost**, this repository contains a complete ML lifecycle pipeline—from synthetic data generation and feature engineering to model training and production-ready API serving.

## 🚀 Key Features

*   **Multivariate Time-Series Generation**: Simulates realistic industrial machinery sensor data (temperature, vibration, pressure, rpm, current, voltage), including natural variance, operational drift, point anomalies, and degradation leading to system failure windows.
*   **Automated Feature Engineering**: Dynamically calculates rolling window statistics and lag-based features to capture temporal dependencies.
*   **Dual-Model Architecture**:
    *   **Anomaly Detection**: Utilizes `IsolationForest` to identify structural breaks and unexpected operational states in the sensor streams.
    *   **Failure Forecasting**: Utilizes `XGBoost` to predict the probability of an impending machine failure within a defined near-term window.
*   **Production-Ready API**: An asynchronous `FastAPI` service providing real-time inference, configurable thresholds, severity scoring, and stubs for data drift monitoring/retraining triggers.

## 🏗️ System Architecture

```mermaid
graph TD
    subgraph Data Pipeline
        A[Synthetic Data Generator] --> B[Raw Sensor Data]
        B --> C[Data Preprocessing Scaling]
        C --> D[Feature Engineering Lags/Rolling Windows]
    end

    subgraph Model Training
        D --> E[Isolation Forest Anomaly]
        D --> F[XGBoost Failure Risk]
        E --> G[(Artifact Store)]
        F --> G
    end

    subgraph API Serving FastAPI
        H[Sensor Telemetry Stream] --> I{API Endpoints}
        I -->|/predict/anomaly| J[Inference Pipeline]
        I -->|/predict/failure-risk| J
        G --> J
        J --> K[Prediction Response]
        K --> L((Alerting / Dashboard))
    end
```

## 🛠️ Getting Started

### Prerequisites
*   Python 3.9+
*   pip

### Local Installation

1.  **Clone the repository and navigate into it.**
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### 1. Generate Data & Train Models

Before running the API, you must generate the data and train the models. This script will populate the `artifacts/` directory. Ensure you're running it from the root of the project.

```bash
python -m src.train
```

*Expected output:* You will see evaluation metrics (ROC AUC, PR AUC, Classification Reports) and the models will be saved to disk.

### 2. Run the API Server

Start the FastAPI application using Uvicorn:

```bash
python -m uvicorn src.api.main:app --reload
```

The server will start at `http://localhost:8000`. You can view the interactive API documentation at `http://localhost:8000/docs`.

### 3. Interacting with the API

You can test the endpoints using `curl` or Postman.

**Single Prediction Request:**
```bash
curl -X 'POST' \
  'http://localhost:8000/predict/failure-risk' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "machine_id": 1,
  "temperature": 85.0,
  "vibration": 3.5,
  "pressure": 150.0,
  "rpm": 3200.0,
  "current": 18.0,
  "voltage": 230.0
}'
```

**Expected Response Layout:**
```json
{
  "machine_id": 1,
  "anomaly_score": 0.82,
  "anomaly_label": 1,
  "failure_probability": 0.91,
  "severity_level": "CRITICAL",
  "alert_decision": true
}
```

## 🐳 Docker Deployment

To run the application inside a Docker container:

1.  **Build the Docker image:**
    ```bash
    docker build -t predictive-maintenance-api .
    ```
2.  **Run the container:**
    ```bash
    docker run -p 8000:8000 predictive-maintenance-api
    ```

## 📂 Project Structure

```
├── artifacts/             # Serialized models and scalers (Generated after train.py)
├── configs/               # Thresholds and hyperparameter configs
├── data/                  # Synthetic generated data
├── src/
│   ├── api/               # FastAPI routes and schemas
│   ├── features/          # Preprocessing and Feature Engineering
│   ├── generator/         # Synthetic data generation logic
│   ├── models/            # IsolationForest and XGBoost wrappers
│   └── train.py           # Training orchestrator script
├── tests/                 # Unit and integration tests
├── Dockerfile             # Containerization instructions
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```
