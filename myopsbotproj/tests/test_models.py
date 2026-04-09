# tests/test_models.py
import os
import shutil
import pandas as pd
import numpy as np
import pytest
from pathlib import Path
from src.models.train import train


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models" / "artifacts"


@pytest.fixture
def fake_dataframe():
    np.random.seed(42)
    return pd.DataFrame({
        "feature1": np.random.rand(200),
        "feature2": np.random.rand(200),
        "feature3": np.random.rand(200),
        "bot":      np.random.randint(0, 2, 200)
    })


def test_train_saves_models(monkeypatch, fake_dataframe):

    monkeypatch.setattr(
        "src.models.train.load_raw_data",
        lambda path: fake_dataframe
    )

    monkeypatch.setattr(
        "src.models.train.clean_data",
        lambda df: df
    )

  
    monkeypatch.setattr(
        "src.models.train.build_features",
        lambda df, reference_date=None: df
    )

    
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)

    X_test, y_test = train()

   
    assert len(X_test) > 0
    assert len(y_test) > 0
    assert len(X_test) == len(y_test)

    
    assert (MODEL_DIR / "xgb_model_v1.pkl").exists(), "XGBoost model not saved"
    assert (MODEL_DIR / "dt_model_v1.pkl").exists(),  "Decision tree model not saved"
    assert (MODEL_DIR / "rf_model_v1.pkl").exists(),  "Random forest model not saved"
    assert (MODEL_DIR / "lr_model_v1.pkl").exists(),  "Logistic regression model not saved"
   
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)
