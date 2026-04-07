# tests/test_preprocess.py

import pandas as pd
import numpy as np
from myopsbotproj.src.data.preprocess import clean_data


def create_sample_dataframe():
    return pd.DataFrame({
        "id": [1, 1],  # duplicate id
        "id_str": [123, 123],
        "verified": [True, True],
        "default_profile": [False, False],
        "default_profile_image": [True, True],
        "has_extended_profile": ["True", "False"],
        "description": [None, "  Hello   world  "],
        "status": [None, "Test status"],
        "created_at": ["2020-01-01", "01-02-2020"],
        "screen_name": ["@User1", "@User1"],
        "name": ["  JOHN DOE  ", "  JOHN DOE  "],
        "followers_count": [-10, 100],
        "friends_count": [-5, 50],
        "listedcount": [-1, 10],
        "favourites_count": [-3, 5],
        "statuses_count": [-7, 20],
        "bot": [0, 0]
    })



def test_duplicates_and_id_removed():
    df = create_sample_dataframe()
    cleaned = clean_data(df)

    # Duplicate should be removed
    assert cleaned.shape[0] == 1

    # 'id' column should be dropped
    assert "id" not in cleaned.columns



def test_boolean_columns_converted_to_int():
    df = create_sample_dataframe()
    cleaned = clean_data(df)

    assert cleaned["verified"].dtype == int
    assert cleaned["default_profile"].dtype == int
    assert cleaned["default_profile_image"].dtype == int
    assert cleaned["has_extended_profile"].dtype == int



def test_text_cleaning():
    df = create_sample_dataframe()
    cleaned = clean_data(df)

   
    assert cleaned["name"].iloc[0] == "john doe"

    # @ removed
    assert cleaned["screen_name"].iloc[0] == "User1"

    # description missing filled
    assert cleaned["description"].iloc[0] == ""



def test_created_at_is_datetime():
    df = create_sample_dataframe()
    cleaned = clean_data(df)

    assert pd.api.types.is_datetime64_any_dtype(cleaned["created_at"])



def test_numeric_columns_non_negative():
    df = create_sample_dataframe()
    cleaned = clean_data(df)

    numeric_cols = [
        "followers_count", "friends_count",
        "listedcount", "favourites_count",
        "statuses_count"
    ]

    for col in numeric_cols:
        assert (cleaned[col] >= 0).all()

