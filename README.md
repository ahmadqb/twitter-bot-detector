# Twitter Bot Detector 🤖

![Predict Pipeline](https://github.com/ahmadqb/twitter-bot-detector/actions/workflows/predict.yml/badge.svg)

A machine learning system for detecting bots on Twitter/X, built with an end-to-end MLOps pipeline covering experiment tracking, REST API serving, and CI/CD automation.

---

## Project Overview

Started as a graduation project on social media bot detection, now extended into a production-ready MLOps pipeline.

The model ingests Twitter account data, applies feature engineering, and classifies accounts as **bot** or **human**.

---

## Results

 Model : Accuracy 
 XGBoost : **92%** 
 Random Forest 
 Decision Tree  
 Logistic Regression 

All runs tracked and compared in MLflow.

---

## Features Engineered

- Friends/followers ratio
- Account age in years
- Tweets per year
- Profile quality score
- Bag-of-words bot flags (screen name, description, status)
- Reputation/activity imbalance
- Asymmetric social activity ratio

---

## Project Structure

```
.
├── myopsbotproj
│   ├── config
│   │   ├── config.yaml
│   │   └── model_params.yaml
│   ├── conftest.py
│   ├── data
│   │   ├── interim
│   │   │   └── twitter_data_cleaned.csv
│   │   ├── new
│   │   │   └── new_data.csv
│   │   ├── processed
│   │   │   ├── features.parquet
│   │   │   └── twitter_features.parquet
│   │   ├── raw
│   │   │   └── botDATAn.csv
│   │   └── test
│   │       └── test_data.csv
│   ├── docker-compose.yml
│   ├── Dockerfile
│   ├── models
│   │   └── artifacts
│   │       ├── dt_model_v1.pkl
│   │       ├── lr_model_v1.pkl
│   │       ├── rf_model_v1.pkl
│   │       └── xgb_model_v1.pkl
│   ├── notebooks
│   │   └── exploratory_eda.ipynb
│   ├── README.md
│   ├── reports
│   │   ├── metrics
│   │   │   ├── dt_metrics.json
│   │   │   ├── lr_metrics.json
│   │   │   ├── metrics_summary.json
│   │   │   ├── rf_metrics.json
│   │   │   └── xgb_metrics.json
│   │   └── predictions
│   │       └── predictions.csv
│   ├── requirements.txt
│   ├── run.py
│   ├── src
│   │   ├── api
│   │   │   └── app.py
│   │   ├── data
│   │   │   ├── load_data.py
│   │   │   └── preprocess.py
│   │   ├── features
│   │   │   └── build_features.py
│   │   ├── models
│   │   │   ├── evaluate.py
│   │   │   ├── predict.py
│   │   │   └── train.py
│   │   ├── pipeline
│   │   │   └── predictPipeline.py
│   │   └── visualization
│   │       └── plot.py
│   ├── tests
│   │   ├── test_features.py
│   │   ├── test_models.py
│   │   └── test_preprocess.py
│   └── venv
│       ├── bin
│       │   ├── python -> python3
│       │   ├── python3 -> /usr/bin/python3
│       │   └── python3.10 -> python3
│       ├── include
│       ├── lib
│       │   └── python3.10
│       │       └── site-packages
│       ├── lib64 -> lib
│       └── pyvenv.cfg
└── README.md

29 directories, 42 files


```

---

## MLOps Pipeline

### 1. Experiment Tracking — MLflow
All training runs log parameters, metrics, and model artifacts automatically.

```bash
python run.py --mode train
mlflow ui --backend-store-uri file:///path/to/mlruns
```

### 2. REST API — FastAPI
Two prediction endpoints:

```
POST /predict/raw     # accepts raw account data, runs full pipeline internally
POST /predict/manual  # accepts pre-engineered features, for testing
```

```bash
uvicorn src.api.app:app --reload
# open http://127.0.0.1:8000/docs
```

### 3. CI/CD — GitHub Actions
Automated inference pipeline triggered manually or via API:
- Runs all tests first (pytest)
- Only proceeds to prediction if all tests pass
- Saves prediction results as downloadable artifacts

### 4. Containerization — Docker + Docker Compose
The API and MLflow tracking server are fully containerized and orchestrated with Docker Compose.

**Build and run locally:**
```bash
docker build -t bot-detector .
docker run -p 8000:8000 bot-detector
```

**Run full stack (API + MLflow UI):**
```bash
docker compose up --build
# API        → http://localhost:8000/docs
# MLflow UI  → http://localhost:5000
```

Services:
- `api` — FastAPI app served by Uvicorn, mounts local model artifacts and data
- `mlflow` — MLflow tracking server, mounts local `mlruns/` for experiment history

---

### 5. Cloud Storage — AWS ECR
Docker images are stored in a private AWS Elastic Container Registry repository.

**Repository:** `121154743800.dkr.ecr.us-east-1.amazonaws.com/bot-detector-api`

**Push a new image manually:**
```bash
aws ecr get-login-password --region us-east-1 \
  | docker login --username AWS --password-stdin \
    121154743800.dkr.ecr.us-east-1.amazonaws.com

docker tag myopsbotproj-api:latest \
  121154743800.dkr.ecr.us-east-1.amazonaws.com/bot-detector-api:latest

docker push \
  121154743800.dkr.ecr.us-east-1.amazonaws.com/bot-detector-api:latest
```

**Automated via CI/CD:** The `docker-publish.yml` workflow builds and pushes a fresh image to ECR on every push to `main`, or can be triggered manually via GitHub Actions.

---

## Setup

```bash
# create environment
conda create --name bot-detector python=3.10
conda activate bot-detector

# install dependencies
pip install -r requirements.txt

# train models
python run.py --mode train

# run predictions
python run.py --mode predict

# start API
uvicorn src.api.app:app --reload
```

---

## Tech Stack

`Python` `XGBoost` `Scikit-learn` `FastAPI` `MLflow` `Pandas` `GitHub Actions` `Docker` `AWS ECR`
