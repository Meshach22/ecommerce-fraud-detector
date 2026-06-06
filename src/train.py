import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import joblib

def generate_fraud_data():
    """Generates a highly realistic, imbalanced e-commerce transaction dataset."""
    print("Simulating e-commerce transaction stream...")
    np.random.seed(42)
    n_samples = 50000
    
    # 0.4% fraud rate (Extremely rare event: 200 fraud cases out of 50,000 transactions)
    fraud_rate = 0.004
    y = np.random.choice([0, 1], size=n_samples, p=[1 - fraud_rate, fraud_rate])
    
    # Base features: Amount and Age
    amount = np.random.exponential(scale=50, size=n_samples) + 5
    age = np.random.randint(18, 75, size=n_samples)
    
    # Behavior features: Login failures & location mismatches
    login_failures = np.random.poisson(lam=0.2, size=n_samples)
    
    # Engineering relationships: True fraud patterns usually have high amounts or login failures
    for i in range(n_samples):
        if y[i] == 1:
            amount[i] *= np.random.uniform(5, 15)  # Fraudsters spend drastically more
            login_failures[i] += np.random.randint(2, 6)  # Account takeover signal
            
    # Categorical features
    payment_methods = np.random.choice(['Credit Card', 'UPI', 'NetBanking', 'Debit Card'], size=n_samples)
    device_type = np.random.choice(['Mobile App', 'Desktop Web', 'Mobile Web'], size=n_samples)
    
    df = pd.DataFrame({
        'TransactionAmount': amount,
        'CustomerAge': age,
        'LoginFailures': login_failures,
        'PaymentMethod': payment_methods,
        'DeviceType': device_type,
        'IsFraud': y
    })
    
    # Save a local copy to data/ folder
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/transactions.csv', index=False)
    print(f"Dataset generated with {n_samples} rows. Total Fraud cases found: {df['IsFraud'].sum()}")
    return df

def build_and_train():
    # 1. Load data
    df = generate_fraud_data()
    
    X = df.drop(columns=['IsFraud'])
    y = df['IsFraud']
    
    # 2. Split data before applying SMOTE to prevent data leakage!
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Define feature transformers
    numeric_features = ['TransactionAmount', 'CustomerAge', 'LoginFailures']
    categorical_features = ['PaymentMethod', 'DeviceType']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    
    # 4. Create an Advanced Imbalanced Pipeline
    # Notice we use ImbPipeline here because a regular sklearn pipeline cannot execute SMOTE!
    pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(sampling_strategy=0.1, random_state=42)), # Synthetically buffs fraud up to 10% of majority class
        ('classifier', xgb.XGBClassifier(
            n_estimators=100, 
            max_depth=5, 
            learning_rate=0.1,
            scale_pos_weight=3, # Gives remaining fraud data 3x extra importance weight
            random_state=42,
            eval_metric='logloss'
        ))
    ])
    
    # 5. Train the model
    print("\nTraining the cost-sensitive XGBoost model + SMOTE sampling...")
    pipeline.fit(X_train, y_train)
    
    # 6. Evaluate Performance
    y_pred = pipeline.predict(X_test)
    
    print("\n--- Advanced Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred))
    
    print("\n--- Model Classification Report ---")
    print(classification_report(y_test, y_pred))
    
    # 7. Save model pipeline
    os.makedirs('models', exist_ok=True)
    model_path = os.path.join('models', 'fraud_model.joblib')
    joblib.dump(pipeline, model_path)
    print(f"\nModel successfully saved to {model_path}")

if __name__ == '__main__':
    build_and_train()