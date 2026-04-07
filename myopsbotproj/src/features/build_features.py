# src/features/build_features.py

import pandas as pd
import numpy as np
import re


def build_features(df: pd.DataFrame, reference_date: pd.Timestamp = None) -> pd.DataFrame:
   

    df = df.copy()

    if reference_date is None:
        reference_date = pd.Timestamp("2024-01-01", tz="UTC")  

    
    if 'name' in df.columns:
        df['name_has_digits'] = (
            df['name']
            .astype(str)
            .str.contains(r'\d', regex=True)
            .astype(int)
        )

    
    df['friends_followers_ratio'] = (
        (df['friends_count'] + 1) /
        (df['followers_count'] + 1)
    )

    df['listed_per_follower'] = (
        (df['listedcount'] + 1) /
        (df['followers_count'] + 1)
    )

    
    df['profile_quality_score'] = (
        (df['has_extended_profile'] == 0).astype(int) +
        (df['default_profile'] == 1).astype(int) +
        (df['default_profile_image'] == 1).astype(int) +
        (df['verified'] == 0).astype(int)
    ) / 4

    
    df['reputation_activity_imbalance'] = np.log1p(
        np.abs(
            (df['statuses_count'] / (df['followers_count'] + 1)) -
            (df['listedcount'] / (df['followers_count'] + 1))
        )
    )

    
    df['asymmetric_social_activity_ratio'] = np.log1p(
        (df['friends_count'] / (df['followers_count'] + 1)) *
        (df['statuses_count'] / (df['favourites_count'] + 1))
    )

    
    if 'created_at' in df.columns:
        df['account_age_years'] = (
            (reference_date - df['created_at'])
            .dt.days / 365.25
        )

        df['tweets_per_year'] = (
            df['statuses_count'] /
            (df['account_age_years'] + 0.01)
        )

    
    bag_of_words_bot = (
        r'bot|b0t|cannabis|tweet me|follow.*back|retweet|shoutout|promo|'
        r'daily.*update|mishear|follow me|updates every|gorilla|yes_ofc|'
        r'forget|expos|fuck|kill|clit|bbb|truthe|fake|anony|free|virus|funky|'
        r'RNA|kuck|jargon|nerd|swag|jack|bang|bonsai|chick|prison|paper|'
        r'pokem|xx|freak|ffd|dunia|clone|genie|onlyman|emoji|joke|'
        r'troll|droop|wow|cheese|yeah|bio|magic|wizard|face'
    )

    text_cols = ['screen_name', 'name', 'description', 'status']

    for col in text_cols:
        if col in df.columns:
            df[f'{col}_binary'] = (
                df[col]
                .astype(str)
                .str.contains(bag_of_words_bot, case=False, na=False)
                .astype(int)
            )

    
    df['listed_count_binary'] = (
        df['listedcount'] <= 50
    ).astype(int)

    return df
