import pandas as pd
import os

def load_garments_worker_productivity(csv_path='garments_worker_productivity.csv'):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found at path: {csv_path}")

    df = pd.read_csv(csv_path)
    return df

def main():
    try:
        df = load_garments_worker_productivity()
        print("Data loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        print("\nFirst 5 rows:")
        print(df.head())
        print("\nColumn names:")
        print(df.columns.tolist())
    except Exception as e:
        print(f"Error loading data: {e}")

if __name__ == "__main__":
    main()
