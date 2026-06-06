import os
import pandas as pd
import joblib

def simulate_realtime_api():
    """Simulates an API endpoint receiving fresh transactions for live scoring."""
    model_path = os.path.join('models', 'fraud_model.joblib')
    
    # 1. Safety Check: Make sure the model exists before scoring
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No trained model found at {model_path}. Please run train.py first!")
        
    print("Loading optimized fraud detection model pipeline...")
    pipeline = joblib.load(model_path)
    
    # 2. Simulate 3 distinct incoming customer payloads hitting our server
    print("\nReceiving live transaction payloads...")
    
    incoming_data = pd.DataFrame([
        {
            'TransactionAmount': 45.50,
            'CustomerAge': 34,
            'LoginFailures': 0,
            'PaymentMethod': 'UPI',
            'DeviceType': 'Mobile App'
        },
        {
            'TransactionAmount': 1200.00,  # Extremely high amount flag
            'CustomerAge': 28,
            'LoginFailures': 4,            # Account takeover indicator flag
            'PaymentMethod': 'Credit Card',
            'DeviceType': 'Desktop Web'
        },
        {
            'TransactionAmount': 15.00,
            'CustomerAge': 62,
            'LoginFailures': 1,
            'PaymentMethod': 'NetBanking',
            'DeviceType': 'Mobile Web'
        }
    ])
    
    # 3. Process probabilities through the model
    probabilities = pipeline.predict_proba(incoming_data)[:, 1]
    
    # 4. Apply Business Logic Thresholds (The Decision Engine)
    print("\n=== LIVE RISK SCORING SYSTEM ===")
    print("-" * 75)
    
    for idx, prob in enumerate(probabilities):
        row = incoming_data.iloc[idx]
        amount = row['TransactionAmount']
        failures = row['LoginFailures']
        age = row['CustomerAge']
        method = row['PaymentMethod']
        device = row['DeviceType']
        
        print(f"Transaction #{idx+1}")
        print(f"  [Features] Amount: ₹{amount:<6} | Login Failures: {failures:<2} | Age: {age:<2} | Dev: {device}")
        print(f"  [Result]   Fraud Probability: {prob * 100:.2f}%")
        
        # Risk thresholds applied to raw model output
        if prob < 0.20:
            print("  🟢 ACTION: APPROVED (Low Risk)")
        elif 0.20 <= prob <= 0.75:
            print("  🟡 ACTION: HOLD - TRIGGER STEP-UP OTP/BIOMETRIC AUTHENTICATION")
        else:
            print("  🔴 ACTION: BLOCKED IMMEDIATELY (High Fraud Risk - Flagged for Security Analyst)")
            
        print("-" * 75)

if __name__ == '__main__':
    simulate_realtime_api()
        