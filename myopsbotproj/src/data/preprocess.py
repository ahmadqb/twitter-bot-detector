# src/data/preprocess.py

import pandas as pd
import numpy as np


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    

    df = df.copy()

    
    df = df.drop_duplicates()
    if 'id' in df.columns:
        df = df.drop_duplicates(subset=['id'])

    
    if 'id' in df.columns:
        df = df.drop(columns=['id'])

   
    bool_cols = ['verified', 'default_profile', 'default_profile_image', 'has_extended_profile']
    for col in bool_cols:
        if col in df.columns:
            df[col] = (
            df[col]
            .astype(str)                   
            .str.lower()
            .map({'true': 1, '1': 1,
                  'false': 0, '0': 0})
            .fillna(0)
            .astype(int)
        )
            
            
    for col in bool_cols:
        if col in df.columns:
          df[col] = df[col].map({'True': 1, 'true': 1, True: 1, '1': 1,'False': 0, 'false': 0, False: 0, '0': 0}).fillna(0).astype(int)

    if 'id_str' in df.columns:
        df['id_str'] = df['id_str'].astype(str)

    
    for col in ['description', 'status']:
        if col in df.columns:
            df[col] = df[col].fillna('')

    
  
    
    if 'created_at' in df.columns:
        df['created_at'] = pd.to_datetime(
            df['created_at'],
            errors='coerce',
            utc=True
        )

        
        mask = df['created_at'].isna()
        if mask.sum() > 0:
            df.loc[mask, 'created_at'] = pd.to_datetime(
                df.loc[mask, 'created_at'],
                errors='coerce',
                dayfirst=True,
                utc=True
            )

        
        if df['created_at'].isna().sum() > 0:
            median_date = df['created_at'].median()
            df['created_at'] = df['created_at'].fillna(median_date)

    
   
    
    text_cols = ['screen_name', 'description', 'name']

    for col in text_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .str.replace(r'\s+', ' ', regex=True)
            )

    if 'name' in df.columns:
        df['name'] = df['name'].str.lower()

    if 'screen_name' in df.columns:
        df['screen_name'] = df['screen_name'].str.replace('@', '', regex=False)

    
   
   
    numeric_cols = [
        'followers_count', 'friends_count',
        'listedcount', 'favourites_count',
        'statuses_count'
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)

    return df
