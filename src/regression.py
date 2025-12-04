import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

def prepare_day_data(df):
    """Extract features and encode target (same as your notebook)"""
    X = df[['targeted_productivity', 'incentive', 'actual_productivity', 'no_of_workers', 'over_time']]
    le_day = LabelEncoder()
    y = le_day.fit_transform(df['day'])
    
    print("Day encoding:", dict(zip(le_day.classes_, range(len(le_day.classes_)))))
    return X, y, le_day

def train_and_evaluate(df):
    """Complete training + evaluation (exact notebook flow)"""
    X, y, le_day = prepare_day_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
   
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
   
    model = LogisticRegression(
        max_iter=1000, 
        random_state=42, 
        multi_class='multinomial', 
        solver='lbfgs'
    )
    model.fit(X_train_scaled, y_train)
  
    y_pred = model.predict(X_test_scaled)
    
    day_names = le_day.classes_
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=day_names))
    
    test_samples = X_test.iloc[0:10]
    test_samples_scaled = scaler.transform(test_samples)
    predictions = model.predict(test_samples_scaled)
    probabilities = model.predict_proba(test_samples_scaled)
    
    print("\nSample Predictions (first 10):")
    for i, (true_day, pred_day, probs) in enumerate(zip(y_test[0:10], predictions, probabilities)):
        print(f"\nSample {i+1}:")
        print(f"  True: {true_day}, Predicted: {le_day.inverse_transform([pred_day])[0]}")
        print(f"  Confidence: {np.max(probs):.1%}")
        print(f"  Probs: {dict(zip(le_day.classes_, probs.round(3)))}")
    
    return model, scaler, le_day

def save_model(model, scaler, le_day):
    """Save trained model"""
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/day_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(le_day, "models/label_encoder.pkl")
    print("\n Model saved to 'models/' folder!")
