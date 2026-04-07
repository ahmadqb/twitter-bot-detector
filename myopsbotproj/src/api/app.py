import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List


model = joblib.load("models/artifacts/xgb_model_v1.pkl")


class Features(BaseModel):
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
        schema_extra = {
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

app = FastAPI(title="Bot Detection API")

@app.get("/")
def home():
    return {"message": "Bot Detection API is running. Use POST /predict"}

@app.post("/predict")
def predict(features: Features):
  
    input_df = pd.DataFrame([features.dict()])

    
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0].tolist()

    return {
        "prediction": int(pred),
        "probability": proba,  
        "class": "bot" if pred == 1 else "human"
    }
