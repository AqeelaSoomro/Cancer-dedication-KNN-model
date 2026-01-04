
import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Breast Cancer Predictor",
    page_icon="🩺",
    layout="wide"
)

# ---------------- Custom CSS ----------------
st.markdown("""
<style>
body {
    background-color: #f5f7fa;
}
.main-title {
    font-size: 42px;
    font-weight: 700;
    text-align: center;
    color: #ffffff;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #e8e8e8;
}
.header-box {
    background: linear-gradient(135deg, #667eea, #764ba2);
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 30px;
}
.card {
    background-color: #ffffff;
    padding: 25px;
    border-radius: 16px;
    box-shadow: 0px 10px 30px rgba(0,0,0,0.08);
    margin-bottom: 25px;
}
.result-benign {
    background-color: #e6fffa;
    padding: 25px;
    border-radius: 15px;
    color: #065f46;
    font-size: 26px;
    font-weight: 700;
    text-align: center;
}
.result-malignant {
    background-color: #fee2e2;
    padding: 25px;
    border-radius: 15px;
    color: #7f1d1d;
    font-size: 26px;
    font-weight: 700;
    text-align: center;
}
.footer {
    text-align: center;
    color: #6b7280;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Header ----------------
st.markdown("""
<div class="header-box">
    <div class="main-title">🩺 Breast Cancer Prediction System</div>
    <div class="subtitle">AI-powered KNN model for early cancer detection</div>
</div>
""", unsafe_allow_html=True)

# ---------------- Load Model ----------------
model = joblib.load("knn_breast_cancer_model.pkl")
scaler = joblib.load("scaler.pkl")

data = load_breast_cancer()
feature_names = data.feature_names

# ---------------- Input Section ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📋 Enter Tumor Features")

col1, col2 = st.columns(2)
user_input = []

for i, feature in enumerate(feature_names):
    if i < len(feature_names) / 2:
        value = col1.number_input(feature, min_value=0.0, format="%.4f")
    else:
        value = col2.number_input(feature, min_value=0.0, format="%.4f")
    user_input.append(value)

st.markdown('</div>', unsafe_allow_html=True)

# ---------------- Prediction ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)

if st.button("🔍 Predict Cancer Type", use_container_width=True):
    input_array = np.array(user_input).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)[0]

    if prediction == 0:
        st.markdown('<div class="result-benign">✅ Benign (Non-Cancerous)</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="result-malignant">⚠️ Malignant (Cancerous)</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ---------------- Footer ----------------
st.markdown("""
<div class="footer">
    Model: K-Nearest Neighbors (KNN) <br>
    Dataset: Breast Cancer Wisconsin (Sklearn)
</div>
""", unsafe_allow_html=True)
