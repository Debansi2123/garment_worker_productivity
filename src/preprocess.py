import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def clean_data(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    if "department" in df.columns:
        df["department"] = df["department"].str.strip().str.lower().replace("sweing", "sewing")
    if "day" in df.columns:
        df["day"] = df["day"].astype(str).str.strip()
    return df

def preprocess_and_split(df, target_col="actual_productivity", test_size=0.2, random_state=42):
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    num_feats = X.select_dtypes(include=np.number).columns.tolist()
    cat_feats = X.select_dtypes(include=object).columns.tolist()
    
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_feats),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_feats)
    ])
    
    pipeline = Pipeline([("preprocessor", preprocessor)])
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    pipeline.fit(X_train)
    X_train_proc = pipeline.transform(X_train)
    X_test_proc = pipeline.transform(X_test)
    
    return X_train_proc, X_test_proc, y_train, y_test, pipeline
