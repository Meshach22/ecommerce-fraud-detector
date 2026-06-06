import os
import joblib
import pandas as pd
import streamlit as st

# 1. Set up the web page configurations
st.set_page_config(
    page_title="Enterprise Fraud Risk Operations",
    page_icon="🛡️",
    layout="wide"
)

# 2. Page Header Layout
st.title("🛡️ Enterprise Fraud Detection & Risk Operations Dashboard")
st.markdown("### Real-Time Live Transaction Risk Scoring Terminal")
st.write("This dashboard simulates an internal security portal used by risk analysts to evaluate transaction threat metrics.")
st.write("---")

# 3. Load our ML Brain in the background
MODEL_PATH = os.path.join('models', 'fraud_model.joblib')

@st.cache_resource
def load_production_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    else:
        st.error(f"Critical Error: Model file missing at {MODEL_PATH}. Please run train.py first!")
        return None

pipeline = load_production_model()

if pipeline is not None:
    # 4. Create Sidebar inputs to represent incoming customer features
    st.sidebar.header("📥 Live Transaction Features")
    
    amount = st.sidebar.number_input("Transaction Amount (₹)", min_value=1.0, max_value=100000.0, value=45.5, step=10.0)
    failures = st.sidebar.slider("Failed Login Attempts (Last 10 min)", min_value=0, max_value=10, value=0)
    age = st.sidebar.slider("Customer Age", min_value=18, max_value=100, value=34)
    
    payment_method = st.sidebar.selectbox("Payment Gateway Method", ['UPI', 'Credit Card', 'NetBanking', 'Debit Card'])
    device_type = st.sidebar.selectbox("Customer Device Profile", ['Mobile App', 'Desktop Web', 'Mobile Web'])
    
    # 5. Build the real-time scoring trigger layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📋 Submitted Payload Metrics")
        # Format the user inputs into a structured payload dataframe matching our pipeline rules
        payload_data = {
            'TransactionAmount': [amount],
            'CustomerAge': [age],
            'LoginFailures': [failures],
            'PaymentMethod': [payment_method],
            'DeviceType': [device_type]
        }
        df_payload = pd.DataFrame(payload_data)
        st.dataframe(df_payload, use_container_width=True)
        
    with col2:
        st.subheader("⚡ Automated Evaluation Engine")
        
        # When user clicks or updates data, evaluate instantly
        prob = pipeline.predict_proba(df_payload)[0, 1]
        prob_pct = prob * 100
        
        # Display the computed risk score
        st.metric(label="Fraud Probability Rating", value=f"{prob_pct:.2f}%")
        
        # Apply the Business Decision Rule Thresholds and display custom UI alerts
        if prob < 0.20:
            st.success("🟢 RECOMMENDED ACTION: APPROVED\n\nTransaction is safe. Zero friction applied.")
            st.toast("Transaction cleared successfully!", icon="✅")
        elif 0.20 <= prob <= 0.75:
            st.warning("🟡 RECOMMENDED ACTION: HOLD / STEP-UP CHALLENGE\n\nPrompting instant 2-Factor OTP/Biometric check.")
        else:
            st.error("🔴 RECOMMENDED ACTION: BLOCK IMMEDIATELY\n\nHigh-Risk Signature Detected. Account temporarily suspended.")
            st.toast("Threat Blocked!", icon="🚨")
            
    # 6. Add an analyst metrics summary module at the bottom
    st.write("---")
    st.subheader("📊 Analytical Threshold Controls")
    st.info(f"💡 **System Insights:** When `LoginFailures` increases or `TransactionAmount` spikes disproportionately, the XGBoost decision node flags structural patterns learned during model optimization to isolate compromised credentials.")