# tests/test_features.py

import pandas as pd
import numpy as np

from myopsbotproj.src.features.build_features import build_features


def test_build_features_creates_expected_columns():

    df = pd.DataFrame({
        "name": ["Bot123", "Alice"],
        "screen_name": ["@bot_account", "@alice"],
        "description": ["I am a bot", "Hello world"],
        "status": ["follow me", "nice day"],
        "friends_count": [100, 50],
        "followers_count": [10, 200],
        "listedcount": [5, 100],
        "favourites_count": [10, 20],
        "statuses_count": [500, 300],
        "has_extended_profile": [0, 1],
        "default_profile": [1, 0],
        "default_profile_image": [1, 0],
        "verified": [0, 1],
        "created_at": [
            pd.Timestamp("2020-01-01", tz="UTC"),
            pd.Timestamp("2022-01-01", tz="UTC")
        ]
    })

    result = build_features(df)

    
    expected_columns = [
        "name_has_digits",
        "friends_followers_ratio",
        "listed_per_follower",
        "profile_quality_score",
        "reputation_activity_imbalance",
        "asymmetric_social_activity_ratio",
        "account_age_years",
        "tweets_per_year",
        "screen_name_binary",
        "name_binary",
        "description_binary",
        "status_binary",
        "listed_count_binary"
    ]

    for col in expected_columns:
        assert col in result.columns


def test_ratio_calculation():

    df = pd.DataFrame({
        "friends_count": [100],
        "followers_count": [10],
        "listedcount": [5],
        "favourites_count": [10],
        "statuses_count": [500],
        "has_extended_profile": [0],
        "default_profile": [1],
        "default_profile_image": [1],
        "verified": [0],
        "name": ["Bot123"],
        "screen_name": ["bot"],
        "description": ["bot account"],
        "status": ["follow back"],
        "created_at": [pd.Timestamp("2020-01-01", tz="UTC")]
    })

    result = build_features(df)

    
    expected_ratio = 101 / 11
    assert np.isclose(result["friends_followers_ratio"].iloc[0], expected_ratio)


def test_name_has_digits_flag():

    df = pd.DataFrame({
        "name": ["User123"],
        "friends_count": [1],
        "followers_count": [1],
        "listedcount": [1],
        "favourites_count": [1],
        "statuses_count": [1],
        "has_extended_profile": [1],
        "default_profile": [0],
        "default_profile_image": [0],
        "verified": [1]
    })

    result = build_features(df)

    assert result["name_has_digits"].iloc[0] == 1


