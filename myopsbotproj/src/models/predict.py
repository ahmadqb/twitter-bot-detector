#!/usr/bin/env python3
# src/models/predict.py

import os
import joblib
import yaml
import pandas as pd
from src.data.load_data import load_raw_data
from src.data.preprocess import clean_data
from src.features.build_features import build_features
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

def load_config():
    
   CONFIG_PATH = BASE_DIR / "config" / "config.yaml"

   with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

   PARAM_PATH = BASE_DIR / "config" / "model_params.yaml"

   with open(PARAM_PATH, "r") as f:
         model_params = yaml.safe_load(f)

   return config, model_params



def prepare_new_data(path):
    
    df = load_raw_data(path)
    df = clean_data(df)
    
    
    reference_date = pd.Timestamp.now(tz="UTC")
    df = build_features(df, reference_date=reference_date)

    
    if "bot" in df.columns:
        df = df.drop(columns=["bot"])

    
    df = df.select_dtypes(include=["int64", "float64"])

    return df



def predict():
    config, model_config = load_config()

    
    input_path  = BASE_DIR / config["data"]["prediction_input_path"]
    output_path = BASE_DIR / config["paths"]["prediction_output_path"]
    model_name  = model_config["default_prediction_model"]
    model_path  = BASE_DIR / model_config["saved_models"][model_name]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}\n"
            f"Run train.py first to generate model artifacts."
        )

    print(f"Loading model: {model_name}")
    model = joblib.load(model_path)

    print("Preparing new data...")
    X_new = prepare_new_data(input_path)

    print("Generating predictions...")
    predictions = model.predict(X_new)

    results = X_new.copy()
    results["prediction"] = predictions
    results["predicted_label"] = pd.Series(predictions).map({1: "bot", 0: "human"}).values

    
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_new)[:, 1]
        results["bot_probability"] = probabilities.round(4)


    
    os.makedirs(output_path.parent, exist_ok=True)

    print("Saving predictions...")
    results.to_csv(output_path, index=False)

    print(f"Predictions saved to {output_path}")
    print(f"  {predictions.sum()} bot(s) detected out of {len(predictions)} record(s)")
    print("Done.")



if __name__ == "__main__":
    print("="*50)
    print("Starting Twitter Bot Detection Prediction")
    print("="*50)
    predict()
