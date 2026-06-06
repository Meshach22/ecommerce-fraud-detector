import os
import joblib
from flask import Flask, request, jsonify

# Initialize the web application server
app = Flask(__name__)

# Load the trained model pipeline into memory once when the server starts
MODEL_PATH = os.path.join('models', 'fraud_model.joblib')
if os.path.exists(MODEL_PATH):
    print("--> Production Engine: Loading optimized XGBoost fraud model into memory...")
    pipeline = joblib.load(MODEL_PATH)
else:
    raise FileNotFoundError("Critical Error: Trained model file not found in models/ directory!")

@app.route('/predict', methods=['POST'])
def predict_fraud():
    """Live production API endpoint for real-time transaction risk scoring."""
    try:
        # 1. Grab the live JSON payload coming from the e-commerce website
        json_payload = request.get_json()
        
        # If a single dictionary is sent, wrap it in a list to make a proper DataFrame
        if isinstance(json_payload, dict):
            import pandas as pd
            incoming_df = pd.DataFrame([json_payload])
        else:
            return jsonify({'error': 'Invalid format. Data must be a JSON object.'}), 400
            
        # 2. Run real-time prediction probabilities
        fraud_probability = pipeline.predict_proba(incoming_df)[0, 1]
        
        # 3. Apply the Enterprise Decision Engine Logic
        prob_percentage = float(fraud_probability * 100)
        
        if fraud_probability < 0.20:
            action = "APPROVED"
            risk_level = "Low Risk"
            status_code = "🟢"
        elif 0.20 <= fraud_probability <= 0.75:
            action = "TRIGGER_OTP_CHALLENGE"
            risk_level = "Medium Risk"
            status_code = "🟡"
        else:
            action = "BLOCK_TRANSACTION"
            risk_level = "High Fraud Risk"
            status_code = "🔴"
            
        # 4. Return the structured response back to the website instantly
        return jsonify({
            'status': 'success',
            'fraud_probability_percentage': round(prob_percentage, 2),
            'risk_level': risk_level,
            'recommended_action': action,
            'status_indicator': status_code
        }), 200

    except Exception as e:
        return jsonify({'error': f'Failed to process transaction: {str(e)}'}), 500

if __name__ == '__main__':
    # Run the server locally on port 5000
    print("--> Live Fraud Detector API is running on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=False)