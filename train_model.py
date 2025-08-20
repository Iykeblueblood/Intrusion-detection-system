import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

# --- Constants ---
DATASET_PATH = "network_traffic.csv"
MODEL_PATH = "rf_model.joblib"
ENCODERS_PATH = "encoders.joblib"

def load_data(filepath):
    """
    Loads the dataset from a CSV file.
    
    Args:
        filepath (str): The path to the CSV file.
    
    Returns:
        pd.DataFrame: The loaded data, or None if the file is not found.
    """
    try:
        print(f"Loading data from '{filepath}'...")
        return pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: Dataset '{filepath}' not found.")
        print("Please run '1_create_dataset.py' first to generate the data.")
        return None

def preprocess_data(df):
    """
    Preprocesses the data for training.
    
    Args:
        df (pd.DataFrame): The raw dataframe.
        
    Returns:
        tuple: A tuple containing:
            - pd.DataFrame: The processed feature matrix (X).
            - pd.Series: The processed target vector (y).
            - dict: A dictionary of fitted LabelEncoder objects.
    """
    print("Preprocessing data...")
    # For this model, we drop IP addresses as they are high-cardinality features
    df_processed = df.drop(['src_ip', 'dst_ip'], axis=1)

    encoders = {}
    # Encode all object-type columns (protocol, flags, class)
    for col in df_processed.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        encoders[col] = le
    
    X = df_processed.drop('class', axis=1)
    y = df_processed['class']
    
    print("Preprocessing complete.")
    return X, y, encoders

def train_and_evaluate(X, y, encoders):
    """
    Splits data, trains a Random Forest model, and evaluates its performance.
    
    Args:
        X (pd.DataFrame): Feature matrix.
        y (pd.Series): Target vector.
        encoders (dict): The fitted LabelEncoder objects.
        
    Returns:
        RandomForestClassifier: The trained model.
    """
    # Split data, stratifying to maintain class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")

    # Initialize and train the model
    # n_jobs=-1 uses all available CPU cores to speed up training
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    
    print("Training Random Forest model...")
    model.fit(X_train, y_train)
    print("Model training complete.")

    # Evaluate the model
    print("\n--- Model Evaluation ---")
    y_pred = model.predict(X_test)
    
    # Decode the labels back to their original string format for the report
    y_test_labels = encoders['class'].inverse_transform(y_test)
    y_pred_labels = encoders['class'].inverse_transform(y_pred)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test_labels, y_pred_labels))
    
    return model

def save_artifacts(model, encoders, model_path, encoders_path):
    """
    Saves the trained model and encoders to disk using joblib.
    
    Args:
        model: The trained classifier.
        encoders (dict): The dictionary of fitted encoders.
        model_path (str): Path to save the model.
        encoders_path (str): Path to save the encoders.
    """
    print("Saving model and encoders...")
    joblib.dump(model, model_path)
    joblib.dump(encoders, encoders_path)
    print(f"✅ Model saved to '{model_path}'")
    print(f"✅ Encoders saved to '{encoders_path}'")

def main():
    """Main function to orchestrate the model training pipeline."""
    df = load_data(DATASET_PATH)
    if df is not None:
        X, y, encoders = preprocess_data(df)
        model = train_and_evaluate(X, y, encoders)
        save_artifacts(model, encoders, MODEL_PATH, ENCODERS_PATH)

if __name__ == "__main__":
    main()