# load_data.py
import pandas as pd
import os

def load_raw_data(file_path):
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    return pd.read_csv(file_path, encoding="utf-8-sig")


def load_cleaned_data(file_path):
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    return pd.read_csv(file_path)


def load_featured_data(file_path):
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    return pd.read_csv(file_path)


def load_data_for_modeling(cleaned_data_path, features_data_path):
   
    df_cleaned = load_cleaned_data(cleaned_data_path)
    df_features = load_featured_data(features_data_path)
    return df_cleaned, df_features
