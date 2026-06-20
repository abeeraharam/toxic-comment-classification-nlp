# utils/data_loader.py

import pandas as pd
from sklearn.model_selection import train_test_split
import config

def load_and_clean_data(file_path, subset_size=None):
    """
    Loads data from a CSV file, performs initial cleaning, and optionally
    subsamples the data.
    
    Args:
        file_path (str): The path to the CSV file.
        subset_size (int, optional): The number of rows to use. Defaults to None.
        
    Returns:
        pandas.DataFrame: The cleaned and (optionally) subsampled DataFrame.
    """
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Drop columns not needed for binary classification, as done in the notebook
    columns_to_drop = ['severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
    df.drop(columns_to_drop, axis=1, inplace=True)
    
    if subset_size:
        print(f"Subsetting data to first {subset_size} rows.")
        df = df.loc[:subset_size-1, :]
        
    print(f"Data loaded. Shape: {df.shape}")
    return df

def get_train_val_split():
    """
    Loads the training data, cleans it, and splits it into training and
    validation sets according to the project configuration.
    
    Returns:
        tuple: A tuple containing (xtrain, xvalid, ytrain, yvalid).
    """
    train_df = load_and_clean_data(config.TRAIN_DATA_PATH, subset_size=config.TRAIN_SUBSET_SIZE)
    
    # Perform the train-validation split
    xtrain, xvalid, ytrain, yvalid = train_test_split(
        train_df.comment_text.values,
        train_df.toxic.values,
        stratify=train_df.toxic.values,
        random_state=config.RANDOM_STATE,
        test_size=config.VALIDATION_SPLIT,
        shuffle=True
    )
    
    print(f"Data split into training and validation sets.")
    print(f"Training set size: {len(xtrain)}")
    print(f"Validation set size: {len(xvalid)}")
    
    return xtrain, xvalid, ytrain, yvalid