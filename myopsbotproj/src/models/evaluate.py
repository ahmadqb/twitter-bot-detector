#!/usr/bin/env python3
# src/models/evaluate.py

import os
import json
import joblib
import yaml
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from src.data.load_data import load_raw_data
from src.data.preprocess import clean_data
from src.features.build_features import build_features

from pathlib import Path
import mlflow



BASE_DIR = Path(__file__).resolve().parents[2]

def load_config():
    
    CONFIG_PATH = BASE_DIR / "config" / "config.yaml"

    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    PARAM_PATH = BASE_DIR / "config" / "model_params.yaml"
    with open(PARAM_PATH, "r") as f:
        model_config = yaml.safe_load(f)

    return config, model_config



def prepare_data(config):
    
    test_data_path = BASE_DIR / "data" / "test" / "test_data.csv"
    df = pd.read_csv(test_data_path)

    
    df = clean_data(df)
    df = build_features(df)

    
    X = df.drop(columns=["bot"])
    y = df["bot"]

    
    X_train = pd.DataFrame()
    y_train = pd.Series(dtype=int)

    return X_train, X, y_train, y



def evaluate_model(model, X_test, y_test):
    
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
    }

    
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
        except Exception as e:
            print(f"  - Warning: Could not calculate ROC AUC: {str(e)}")
    
    return metrics



def cross_validate_model(model, X, y, random_state):
    
    try:
        kf = KFold(n_splits=10, shuffle=True, random_state=random_state)
        scores = cross_val_score(model, X, y, cv=kf, scoring='accuracy')
        
        return {
            "cv_mean_accuracy": float(scores.mean()),
            "cv_std": float(scores.std())
        }
    except Exception as e:
        print(f"  - Warning: Cross-validation failed: {str(e)}")
        return {
            "cv_mean_accuracy": np.nan,
            "cv_std": np.nan
        }



def evaluate():
 
  
  MLRUNS_DIR = BASE_DIR / "mlruns"

  mlflow.set_tracking_uri(f"file://{MLRUNS_DIR}")
  mlflow.set_experiment("twitter-bot-detector")

  with mlflow.start_run(run_name="evaluation_run"):
 
    print("="*50)
    print("Starting Model Evaluation")
    print("="*50)
    
    config, model_config = load_config()
    
    
    report_dir = config["paths"]["metrics_dir"]
    random_state = config["training"]["random_state"]
    
   

   
    os.makedirs(report_dir, exist_ok=True)
    print(f" Report directory: {report_dir}")

    
    print("Preparing data for evaluation...")
    try:
        X_train, X_test, y_train, y_test = prepare_data(config)
        print(f" Data prepared: {X_train.shape[0]} training samples, {X_test.shape[0]}     test samples")
        print(f" {X_train.shape[1]} numeric features used")
    except Exception as e:
        print(f"Error preparing data: {str(e)}")
        raise

   
    X_full = pd.concat([X_train, X_test])
    y_full = pd.concat([y_train, y_test])

    
    model_files = model_config["saved_models"]
    default_model = model_config["default_prediction_model"]
    
    
    mlflow.log_param("evaluation_type", "test + cross_validation")
    mlflow.log_param("random_state", random_state)
    mlflow.log_param("default_model", default_model)
    mlflow.log_param("num_models_evaluated", len(model_files))
    
    print(f" Found {len(model_files)} models to evaluate")
    print(f" Default prediction model: {default_model}")

    
    for name, model_path in model_files.items():
        print(f"\n{'='*30}")
        print(f"Evaluating {name.upper()} model")
        print(f"{'='*30}")
        print(f"Model path: {model_path}")
        
       
        if not os.path.exists(model_path):
            print(f"  - Model not found at {model_path}. Skipping.")
            continue
        
        try:
           
            print("  - Loading model...")
            model = joblib.load(model_path)
            
         
            print("  - Evaluating on test set...")
            test_metrics = evaluate_model(model, X_test, y_test)
            
          
            print("  - Running cross-validation...")
            cv_metrics = cross_validate_model(model, X_full, y_full, random_state)
            
           
            all_metrics = {**test_metrics, **cv_metrics}
            
            for metric, value in all_metrics.items():
               mlflow.log_metric(f"{name}_{metric}", value)
            
            
            print("\n  Evaluation Metrics:")
            for metric, value in all_metrics.items():
                print(f"    - {metric}: {value:.4f}")
            
            
            metrics_path = os.path.join(report_dir, f"{name}_metrics.json")
            with open(metrics_path, "w") as f:
                json.dump(all_metrics, f, indent=4)
            
            print(f"  - Metrics saved to: {metrics_path}")
            
        except Exception as e:
            print(f"  - Error evaluating {name} model: {str(e)}")
            import traceback
            traceback.print_exc()



if __name__ == "__main__":
    try:
        evaluate()
        print("\n Evaluation completed successfully!")
    except Exception as e:
        print(f"\n Evaluation failed: {str(e)}")
        raise
