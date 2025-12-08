from pathlib import Path
from src.ingestion import load_data
from src.preprocess import clean_data
from src.regression import train_and_evaluate, save_model


def main():
    project_root = Path(__file__).resolve().parent.parent
    file_path = project_root / "data" / "garments_worker_productivity.csv"
    
    print(" Loading data...")
    print("Using file path:", file_path)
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
