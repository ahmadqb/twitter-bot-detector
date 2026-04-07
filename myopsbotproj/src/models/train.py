#!/usr/bin/env python3
# src/models/train.py
import time
import yaml
import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.data.load_data import load_raw_data
from src.data.preprocess import clean_data
from src.features.build_features import build_features
from pathlib import Path
import mlflow







BASE_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)


PARAM_PATH = BASE_DIR / "config" / "model_params.yaml"

with open(PARAM_PATH, "r") as f:
    model_params = yaml.safe_load(f)


raw_path = config["data"]["raw_data_path"]  
if not raw_path:
    raise ValueError("raw_path must be set in config.yaml")



MODEL_DIR = BASE_DIR / "models" / "artifacts" 
TEST_SIZE = config["training"]["test_size"]  
RANDOM_STATE = config["training"]["random_state"]   


reference_date = pd.Timestamp("2026-02-15", tz="UTC")  


def train():
    
    MLRUNS_DIR = BASE_DIR / "mlruns"

    mlflow.set_tracking_uri(f"file://{MLRUNS_DIR}")
    
   
    mlflow.set_experiment("twitter-bot-detector")
    
    with mlflow.start_run(run_name=f"run_{int(time.time())}") as run:
       
        mlflow.log_param("raw_data_path", raw_path)
        mlflow.log_param("model_dir", MODEL_DIR)
        mlflow.log_param("test_size", TEST_SIZE)
        mlflow.log_param("random_state", RANDOM_STATE)
        mlflow.log_param("reference_date", str(reference_date))

        
        for model_name, params in model_params.items():
           
            if model_name in ["xgboost", "decision_tree", "random_forest", "logistic_regression"]:
                for k, v in params.items():
                    mlflow.log_param(f"{model_name}.{k}", v)

        
        df = load_raw_data(raw_path)
        df = clean_data(df)
       
        df = build_features(df, reference_date=pd.Timestamp("2026-02-15", tz="UTC"))

       
        processed_dir = BASE_DIR / "data" / "processed"
        os.makedirs(processed_dir, exist_ok=True)
        features_path = os.path.join(processed_dir, "twitter_features.parquet")
        df.to_parquet(features_path, index=False)
        mlflow.log_artifact(features_path, artifact_path="data_processed")

        
        if "bot" not in df.columns:
            raise ValueError("Target column 'bot' not found.")
        X = df.drop(columns=["bot"])
        y = df["bot"]

        X = X.select_dtypes(include=["int64", "float64"])
        mlflow.log_param("num_features", X.shape[1])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        TESt_DIR = BASE_DIR / "data" / "test"
        os.makedirs(TESt_DIR, exist_ok=True)
       
        test_data = X_test.copy()
        test_data["bot"] = y_test.values
        saveDIR = TESt_DIR / "test_data.csv"
        test_data.to_csv(saveDIR, index=False)

        print("Saved test data for evaluation and prediction")

       
        xgb = XGBClassifier(random_state=RANDOM_STATE, **model_params["xgboost"])
        xgb.fit(X_train, y_train)

        dt = DecisionTreeClassifier(random_state=RANDOM_STATE, **model_params["decision_tree"])
        dt.fit(X_train, y_train)

        rf = RandomForestClassifier(random_state=RANDOM_STATE, **model_params["random_forest"])
        rf.fit(X_train, y_train)

        lr_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(random_state=RANDOM_STATE, **model_params["logistic_regression"]))
        ])
        lr_pipeline.fit(X_train, y_train)

        
        def eval_and_log(model, name):
            y_pred = model.predict(X_test)
            metrics = {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred)),
                "recall": float(recall_score(y_test, y_pred)),
                "f1": float(f1_score(y_test, y_pred))
            }
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]
                metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))

            for k, v in metrics.items():
                mlflow.log_metric(f"{name}_{k}", v)

            return metrics

        xgb_metrics = eval_and_log(xgb, "xgb")
        dt_metrics = eval_and_log(dt, "dt")
        rf_metrics = eval_and_log(rf, "rf")
        lr_metrics = eval_and_log(lr_pipeline, "lr")

       
        metrics_dir = BASE_DIR / "reports" / "metrics"
        
        os.makedirs(metrics_dir, exist_ok=True)
        metrics_path = os.path.join(metrics_dir, "metrics_summary.json")
        metrics_summary = {
            "xgb": xgb_metrics,
            "dt": dt_metrics,
            "rf": rf_metrics,
            "lr": lr_metrics
        }
        with open(metrics_path, "w") as f:
            json.dump(metrics_summary, f, indent=2)
        mlflow.log_artifact(metrics_path, artifact_path="metrics")

        
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(xgb, os.path.join(MODEL_DIR, "xgb_model_v1.pkl"))
        joblib.dump(dt, os.path.join(MODEL_DIR, "dt_model_v1.pkl"))
        joblib.dump(rf, os.path.join(MODEL_DIR, "rf_model_v1.pkl"))
        joblib.dump(lr_pipeline, os.path.join(MODEL_DIR, "lr_model_v1.pkl"))

        mlflow.sklearn.log_model(xgb, "xgb_model")
        mlflow.sklearn.log_model(dt, "dt_model")
        mlflow.sklearn.log_model(rf, "rf_model")
        mlflow.sklearn.log_model(lr_pipeline, "lr_pipeline")

        print("MLflow run id:", run.info.run_id)
        return X_test, y_test


if __name__ == "__main__":
    train()
