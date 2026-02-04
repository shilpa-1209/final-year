import streamlit as st
import numpy as np
import joblib

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Google Play App Success Predictor",
    page_icon="📱",
    layout="centered"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>
/* Background */
.main {
    background-color: #f5f7fa;
}

/* Title */
h1 {
    color: #2c3e50;
    text-align: center;
    font-weight: bold;
}

/* Subheaders */
h2, h3 {
    color: #34495e;
}

/* Button */
div.stButton > button {
    background-color: #4CAF50;
    color: white;
    padding: 0.6em 1.6em;
    border-radius: 10px;
    font-size: 16px;
    font-weight: bold;
    border: none;
}

div.stButton > button:hover {
    background-color: #45a049;
}

/* Success box */
.success-box {
    background-color: #d4edda;
    padding: 15px;
    border-radius: 10px;
    color: #155724;
    font-weight: bold;
    text-align: center;
}

/* Warning box */
.warning-box {
    background-color: #fff3cd;
    padding: 15px;
    border-radius: 10px;
    color: #856404;
    font-weight: bold;
    text-align: center;
}

/* Footer hide */
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------
MODEL_PATH = "artifacts/app_success_logistic_model.pkl"
model = joblib.load(MODEL_PATH)

# --------------------------------------------------
# UI CONTENT
# --------------------------------------------------
st.title("📱 Google Play App Success Predictor")

st.write(
    "This application predicts the **likelihood of success of a planned mobile app** "
    "using machine learning models trained on historical Google Play Store data."
)

st.subheader("Enter App Details")

# ---------------- USER INPUTS ----------------
rating_count = st.number_input(
    "Estimated number of user reviews",
    min_value=0,
    step=1000
)

min_installs = st.number_input(
    "Expected minimum installs",
    min_value=0,
    step=1000
)

max_installs = st.number_input(
    "Expected maximum installs",
    min_value=0,
    step=1000
)

price = st.number_input(
    "App price ($)",
    min_value=0.0,
    step=0.5
)

free = st.selectbox("Is the app free?", ["Yes", "No"])
ads = st.selectbox("Will the app show ads?", ["Yes", "No"])
iap = st.selectbox("Does the app have in-app purchases?", ["Yes", "No"])

# Convert inputs to numeric
free = 1 if free == "Yes" else 0
ads = 1 if ads == "Yes" else 0
iap = 1 if iap == "Yes" else 0

# ---------------- PREDICTION ----------------
if st.button("Predict Success Likelihood"):
    input_data = np.array([[ 
        rating_count,
        min_installs,
        max_installs,
        free,
        price,
        ads,
        iap
    ]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.markdown(
            '<div class="success-box">✅ High likelihood of app success</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="warning-box">⚠️ Lower likelihood of app success</div>',
            unsafe_allow_html=True
        )

    st.write(
        "**Success Probability:**",
        f"{round(probability * 100, 2)} %"
    )

# --------------------------------------------------
# FOOTER NOTE
# --------------------------------------------------
st.caption(
    "⚠️ This is a predictive analytics tool based on historical data. "
    "Predictions indicate probability, not guaranteed outcomes."
)