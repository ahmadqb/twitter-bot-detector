# src/api/app.py
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from pathlib import Path
from src.data.preprocess import clean_data
from src.features.build_features import build_features

# Load model
BASE_DIR = Path(__file__).resolve().parents[2]
model = joblib.load(BASE_DIR / "models/artifacts/xgb_model_v1.pkl")

app = FastAPI(title="Bot Detection API")


# Schemas

class RawAccount(BaseModel):
    """
    Raw Twitter account fields — same as what Twitter API returns.
    preprocess + build_features runs internally.
    Use this endpoint for real data and future Twitter API integration.
    """
    screen_name: str
    name: str
    description: Optional[str] = ""
    status: Optional[str] = ""
    followers_count: int
    friends_count: int
    listedcount: int
    favourites_count: int
    verified: int = 0
    statuses_count: int
    default_profile: int = 0
    default_profile_image: int = 0
    has_extended_profile: int = 0
    created_at: str                     # e.g. "2020-01-15 10:30:00"

    class Config:
        json_schema_extra = {
            "example": {
                "screen_name": "user123",
                "name": "John Doe",
                "description": "I love tweeting",
                "status": "Hello world",
                "followers_count": 152,
                "friends_count": 341,
                "listedcount": 5,
                "favourites_count": 1234,
                "verified": 0,
                "statuses_count": 5678,
                "default_profile": 0,
                "default_profile_image": 0,
                "has_extended_profile": 1,
                "created_at": "2020-03-15 08:00:00"
            }
        }


class EngineeredFeatures(BaseModel):
    """
    Pre-engineered features — for manual testing only.
    Caller is responsible for computing all 22 features correctly.
    """
    followers_count: float
    friends_count: float
    listedcount: float
    favourites_count: float
    verified: int
    statuses_count: float
    default_profile: int
    default_profile_image: int
    has_extended_profile: int
    name_has_digits: int
    friends_followers_ratio: float
    listed_per_follower: float
    profile_quality_score: float
    reputation_activity_imbalance: float
    asymmetric_social_activity_ratio: float
    account_age_years: float
    tweets_per_year: float
    screen_name_binary: int
    name_binary: int
    description_binary: int
    status_binary: int
    listed_count_binary: int

    class Config:
        json_schema_extra = {
            "example": {
                "followers_count": 152,
                "friends_count": 341,
                "listedcount": 5,
                "favourites_count": 1234,
                "verified": 0,
                "statuses_count": 5678,
                "default_profile": 0,
                "default_profile_image": 0,
                "has_extended_profile": 1,
                "name_has_digits": 0,
                "friends_followers_ratio": 2.24,
                "listed_per_follower": 0.03,
                "profile_quality_score": 0.25,
                "reputation_activity_imbalance": 1.2,
                "asymmetric_social_activity_ratio": 0.8,
                "account_age_years": 4.2,
                "tweets_per_year": 1352,
                "screen_name_binary": 0,
                "name_binary": 0,
                "description_binary": 1,
                "status_binary": 0,
                "listed_count_binary": 1
            }
        }


# Endpoints

@app.get("/")
def home():
    return {
        "message": "Bot Detection API is running.",
        "endpoints": {
            "POST /predict/raw":    "accepts raw account data, runs full pipeline",
            "POST /predict/manual": "accepts pre-engineered features, for testing"
        }
    }


@app.post("/predict/raw")
def predict_raw(account: RawAccount):
    """
    Accepts raw Twitter account data.
    Runs clean_data() + build_features() internally before predicting.
    Use this for real data and future Twitter API integration.
    """
    try:
        df = pd.DataFrame([account.dict()])
        df = clean_data(df)
        df = build_features(df, reference_date=pd.Timestamp.now(tz="UTC"))

        if "bot" in df.columns:
            df = df.drop(columns=["bot"])

        X = df.select_dtypes(include=["int64", "float64"])

        pred  = model.predict(X)[0]
        proba = model.predict_proba(X)[0].tolist()

        return {
            "prediction": int(pred),
            "probability": round(proba[1], 4),
            "class": "bot" if pred == 1 else "human"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/manual")
def predict_manual(features: EngineeredFeatures):
    """
    Accepts pre-engineered features directly.
    For manual testing only — caller must compute all 22 features correctly.
    """
    try:
        input_df = pd.DataFrame([features.dict()])
        pred     = model.predict(input_df)[0]
        proba    = model.predict_proba(input_df)[0].tolist()

        return {
            "prediction": int(pred),
            "probability": round(proba[1], 4),
            "class": "bot" if pred == 1 else "human"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
