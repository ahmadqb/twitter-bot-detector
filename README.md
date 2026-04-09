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
myopsbotproj/
├── .github/
│   └── workflows/
│       └── predict.yml       # CI/CD pipeline
├── config/
│   ├── config.yaml           # paths and training settings
│   └── model_params.yaml     # hyperparameters for all models
├── data/
│   ├── raw/                  # original dataset
│   ├── processed/            # feature-engineered parquet
│   ├── new/                  # incoming data for prediction
│   └── test/                 # held-out test split
├── models/
│   └── artifacts/            # saved .pkl model files
├── reports/
│   ├── metrics/              # evaluation metrics JSON
│   └── predictions/          # prediction outputs
├── src/
│   ├── api/
│   │   └── app.py            # FastAPI REST API
│   ├── data/
│   │   ├── load_data.py
│   │   └── preprocess.py
│   ├── features/
│   │   └── build_features.py
│   └── models/
│       ├── train.py
│       ├── evaluate.py
│       └── predict.py
├── tests/
│   ├── test_preprocess.py
│   ├── test_features.py
│   └── test_models.py
├── run.py                    # local entry point
└── requirements.txt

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
*(coming soon)*

### 5. Cloud Storage — AWS ECR
*(coming soon)*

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
