import os
from src.ingestion import load_data
from src.preprocess import clean_data
from src.regression import train_and_evaluate, save_model

def main():
    file_path = "data/garments_worker_productivity.csv"
    
    print(" Loading data...")
    df = load_data(file_path)
    print(f" Data loaded: {df.shape}")
    
    print("\n Cleaning data...")
    df_clean = clean_data(df)
    
    print("\n🚀 Running Logistic Regression (Day Prediction)...")
    model, scaler, le_day = train_and_evaluate(df_clean)
    
    print("\n Saving model...")
    save_model(model, scaler, le_day)
    
    print("\n Done!")

if __name__ == "__main__":
    main()
