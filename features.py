import pandas as pd
import numpy as np

def calculate_vector_magnitudes(df):
    """
    Calculates the combined vector magnitude for Back and Neck sensors.
    """
    # Accelerometer Back Magnitude
    df['ABack_Mag'] = np.sqrt(
        df['ABack_x']**2 + df['ABack_y']**2 + df['ABack_z']**2
    )
    # Accelerometer Neck Magnitude
    df['ANeck_Mag'] = np.sqrt(
        df['ANeck_x']**2 + df['ANeck_y']**2 + df['ANeck_z']**2
    )
    # Gyroscope Back Magnitude
    df['GBack_Mag'] = np.sqrt(
        df['GBack_x']**2 + df['GBack_y']**2 + df['GBack_z']**2
    )
    # Gyroscope Neck Magnitude
    df['GNeck_Mag'] = np.sqrt(
        df['GNeck_x']**2 + df['GNeck_y']**2 + df['GNeck_z']**2
    )
    return df

def extract_sliding_features(df, window_size=50):
    """
    Calculates rolling statistics (mean, std) on sensor magnitudes.
    Assumes df is sorted by time.
    """
    # Columns to compute features on
    target_cols = ['ABack_Mag', 'ANeck_Mag', 'GBack_Mag', 'GNeck_Mag']
    
    # We want to preserve the original index or time, 
    # but rolling operations will drop the first (window_size-1) rows if we don't pad.
    # We'll just drop NaN for simplicity in this unsupervised task.
    
    features = df[target_cols].rolling(window=window_size).agg(['mean', 'std'])
    
    # Flatten MultiIndex columns (e.g., ABack_Mag_mean, ABack_Mag_std)
    features.columns = ['_'.join(col).strip() for col in features.columns.values]
    
    return features.dropna()

def calculate_neck_back_features(df, window_size=50):
    """
    Calculates correlation and interaction features between Neck and Back sensors.
    """
    # Rolling Correlation between Back and Neck Movement
    df['NeckBack_Corr'] = df['ABack_Mag'].rolling(window=window_size).corr(df['ANeck_Mag'])
    
    # Variance Ratio (Back / Neck) - are they moving with same intensity range?
    back_var = df['ABack_Mag'].rolling(window=window_size).var()
    neck_var = df['ANeck_Mag'].rolling(window=window_size).var()
    df['BackNeck_VarRatio'] = back_var / (neck_var + 1e-6) # Avoid div by zero
    
    return df
