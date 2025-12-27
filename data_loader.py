import pandas as pd
import os

CACHE_DIR = "cache"

def load_metadata(filepath="DogInfo.csv"):
    """
    Loads known dog metadata.
    """
    if not os.path.exists(filepath):
        return pd.DataFrame()
    return pd.read_csv(filepath)

def load_dog_data(dog_id, filepath="DogMoveData.csv", chunksize=100000):
    """
    Efficiently loads data for a specific DogID.
    Checks for a cached parquet file first for speed.
    """
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)
        
    cache_file = os.path.join(CACHE_DIR, f"dog_{dog_id}.parquet")
    
    # 1. Try Cache
    if os.path.exists(cache_file):
        try:
            return pd.read_parquet(cache_file)
        except Exception:
            pass # Fallback to CSV if cache corrupted

    # 2. Slow Load from CSV
    if not os.path.exists(filepath):
        return pd.DataFrame()

    chunks = []
    # Using a context manager for the chunk iterator
    with pd.read_csv(filepath, chunksize=chunksize) as reader:
        for chunk in reader:
            # Filter chunk for specific dog
            dog_chunk = chunk[chunk['DogID'] == int(dog_id)]
            if not dog_chunk.empty:
                chunks.append(dog_chunk)
    
    if chunks:
        df = pd.concat(chunks, ignore_index=True)
        # 3. Save to Cache
        df.to_parquet(cache_file, index=False)
        return df
    else:
        return pd.DataFrame()
