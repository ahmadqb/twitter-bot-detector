# src/pipeline/predict_pipeline.py
import os
import json
import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

from src.data.preprocess import clean_data
from src.features.build_features import build_features


BASE_DIR   = Path(__file__).resolve().parents[2]
MODEL_DIR  = BASE_DIR / "models" / "artifacts"
OUTPUT_DIR = BASE_DIR / "data" / "predictions"


def load_model(model_name: str = "xgb"):
    
    path = MODEL_DIR / f"{model_name}_model_v1.pkl"
    if not path.exists():
        raise FileNotFoundError(f"No model found at {path}. Run train.py first.")
    return joblib.load(path)


def run_predict_pipeline(
    input_data,             
    model_name: str = "xgb",
    save_output: bool = True,
) -> pd.DataFrame:
    

    #1. Load input
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    elif isinstance(input_data, str):
        df = pd.read_csv(input_data)
    elif isinstance(input_data, pd.DataFrame):
        df = input_data.copy()
    else:
        raise TypeError(f"input_data must be dict, DataFrame, or CSV path. Got {type(input_data)}")

    print(f"Received {len(df)} record(s) for prediction")

    #2. Preprocess
    df_clean = clean_data(df)
    print("Preprocessing done")

    #3. Build features
   
    reference_date = pd.Timestamp.now(tz="UTC")
    df_features = build_features(df_clean, reference_date=reference_date)
    print(f"  ✓ Features built (reference date: {reference_date.date()})")

    #4. Drop target column if it accidentally came in with the data
    if "bot" in df_features.columns:
        df_features = df_features.drop(columns=["bot"])

    #5. Keep only numeric columns the model was trained on
    X = df_features.select_dtypes(include=["int64", "float64"])

    #6. Load model and predict
    model = load_model(model_name)
    predictions = model.predict(X)

    results = df.copy()                          
    results["prediction"] = predictions    
    results["predicted_label"] = results["prediction"].map({1: "bot", 0: "human"})

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
        results["bot_probability"] = proba.round(4)

    print(f"  ✓ Predictions done — {predictions.sum()} bot(s) detected out of {len(predictions)}")

    #7. Save output 
    if save_output:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        timestamp  = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path   = OUTPUT_DIR / f"predictions_{timestamp}.csv"
        results.to_csv(out_path, index=False)
        print(f"  ✓ Saved → {out_path}")

    return results


if __name__ == "__main__":
    
    import sys

    if len(sys.argv) > 1:
      
        csv_path = sys.argv[1]
        results  = run_predict_pipeline(csv_path)
    else:
        print("Usage: python -m src.pipeline.predict_pipeline <path_to_csv>")
        print("Or import run_predict_pipeline() in your API handler.")
        sys.exit(1)

    print("\nSample output:")
    print(results[["predicted_label", "bot_probability"]].head())
