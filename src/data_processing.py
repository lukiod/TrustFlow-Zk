import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(dataset_name='heart_disease', data_dir='data'):
    """
    Loads, preprocesses, and prepares the specified dataset.
    
    Args:
        dataset_name (str): 'heart_disease' or 'breast_cancer'.
        data_dir (str): Directory containing the dataset files.
        
    Returns:
        A tuple of (features, labels).
    """
    if dataset_name == 'heart_disease':
        # Load the Heart Disease dataset
        file_path = os.path.join(data_dir, 'heart.csv')
        if not os.path.exists(file_path):
             raise FileNotFoundError(f"Dataset file not found at {file_path}. Please download the 'Heart Disease Dataset' and place it in the 'data' folder as 'heart.csv'.")
        
        df = pd.read_csv(file_path)
        
        # Separate features (X) and target (y)
        X = df.drop('target', axis=1)
        y = df['target']
        
    elif dataset_name == 'breast_cancer':
        # Load the Breast Cancer dataset
        file_path = os.path.join(data_dir, 'data.csv')
        if not os.path.exists(file_path):
             raise FileNotFoundError(f"Dataset file not found at {file_path}. Please download the 'Breast Cancer Wisconsin Data' and place it in the 'data' folder as 'data.csv'.")

        df = pd.read_csv(file_path)
        
        # Drop unnecessary columns
        # Note: 'Unnamed: 32' often appears in this dataset due to trailing commas
        cols_to_drop = ['id']
        if 'Unnamed: 32' in df.columns:
            cols_to_drop.append('Unnamed: 32')
            
        df = df.drop(cols_to_drop, axis=1)
        
        # Encode the 'diagnosis' column (M=1, B=0)
        label_encoder = LabelEncoder()
        df['diagnosis'] = label_encoder.fit_transform(df['diagnosis'])
        
        # Separate features (X) and target (y)
        X = df.drop('diagnosis', axis=1)
        y = df['diagnosis']
        
    else:
        raise ValueError("Invalid dataset_name. Choose 'heart_disease' or 'breast_cancer'.")

    # --- Min-Max Normalization (as specified in the paper) ---
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"Dataset: {dataset_name}")
    print(f"Original feature shape: {X.shape}")
    
    return X_scaled, y.values

def select_features(X, y, num_features=10):
    """
    Selects the best features using the chi-squared test.
    
    Args:
        X (np.array): Feature data.
        y (np.array): Label data.
        num_features (int): The number of top features to select.
        
    Returns:
        The transformed feature set with only the selected features.
    """
    # SelectKBest removes all but the k highest scoring features
    selector = SelectKBest(score_func=chi2, k=num_features)
    X_new = selector.fit_transform(X, y)
    
    print(f"Feature selection complete. New feature shape: {X_new.shape}\n")
    return X_new

def partition_data(X, y, num_clients):
    """
    Partitions the data among the clients.
    """
    client_data = []
    partition_size = len(X) // num_clients
    
    for i in range(num_clients):
        start = i * partition_size
        end = start + partition_size
        
        X_client = X[start:end]
        y_client = y[start:end]
        
        # Each client splits its own data into train and test for local evaluation
        X_train, X_test, y_train, y_test = train_test_split(X_client, y_client, test_size=0.2, random_state=42)
        client_data.append(((X_train, y_train), (X_test, y_test)))
        
    return client_data
