import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Titanic ML Dashboard", layout="centered")

# =========================
# LOAD MODEL
# =========================
model = joblib.load("models/logistic_model.pkl")

# =========================
# TITLE
# =========================
st.title("🚢 Titanic Survival Prediction Dashboard")
st.markdown("### Predict survival probability using ML model")

st.divider()

# =========================
# INPUT SECTION
# =========================
st.subheader("🧾 Passenger Details")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.slider("Age", 0, 80, 25)

with col2:
    sibsp = st.number_input("Siblings/Spouses", 0, 5, 0)
    parch = st.number_input("Parents/Children", 0, 5, 0)
    fare = st.number_input("Fare", 0.0, 500.0, 50.0)

embarked = st.selectbox("Embarked", ["S", "C", "Q"])

st.divider()

# =========================
# CREATE INPUT DATA
# =========================
input_data = pd.DataFrame({
    "Pclass": [pclass],
    "Sex": [sex],
    "Age": [age],
    "SibSp": [sibsp],
    "Parch": [parch],
    "Fare": [fare],
    "Embarked": [embarked]
})

# =========================
# PREDICTION
# =========================
if st.button("🔍 Predict Survival"):

    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.success(f"✅ Survived (Probability: {prob:.2f})")
    else:
        st.error(f"❌ Did Not Survive (Probability: {prob:.2f})")

    st.progress(prob)

    st.divider()

    # =========================
    # FEATURE DISPLAY
    # =========================
    st.subheader("📋 Input Summary")
    st.dataframe(input_data)

    # =========================
    # SAMPLE CONFUSION MATRIX (STATIC DEMO)
    # =========================
    st.subheader("📉 Sample Confusion Matrix")

    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(
        [0, 1, 0, 1],
        [0, 1, 1, 1],
        ax=ax
    )
    st.pyplot(fig)

    # =========================
    # SIMPLE INSIGHT
    # =========================
    st.subheader("🧠 Model Insight")

    if sex == "female":
        st.info("Higher survival chance (historical trend)")
    elif pclass == 1:
        st.info("Higher class → better survival chance")
    else:
        st.warning("Lower survival probability group")