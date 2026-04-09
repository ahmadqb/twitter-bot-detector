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


def test_train_saves_models(monkeypatch, fake_dataframe, tmp_path):


    monkeypatch.setattr(
         "src.models.train.MODEL_DIR",
         tmp_path / "artifacts"

    )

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

    
    
    

    X_test, y_test = train()

   
    assert len(X_test) > 0
    assert len(y_test) > 0
    assert len(X_test) == len(y_test)

    
    assert (tmp_path / "xgb_model_v1.pkl").exists(), "XGBoost model not saved"
    assert (tmp_path / "dt_model_v1.pkl").exists(),  "Decision tree model not saved"
    assert (tmp_path / "rf_model_v1.pkl").exists(),  "Random forest model not saved"
    assert (tmp_path / "lr_model_v1.pkl").exists(),  "Logistic regression model not saved"
   
  
  
