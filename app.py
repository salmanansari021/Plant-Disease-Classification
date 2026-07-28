import streamlit as st
import joblib
import pandas as pd


# ==========================================
# LOAD TRAINED KNN MODEL
# ==========================================

model = joblib.load(
    "models/knn_model.pkl"
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Plant Disease Predictor",
    page_icon="🌱",
    layout="centered"
)


# ==========================================
# TITLE
# ==========================================

st.title("🌱 Plant Disease Predictor")

st.write(
    "Enter the plant and environmental conditions "
    "to predict whether the plant is Healthy or Diseased."
)


# ==========================================
# USER INPUTS
# ==========================================

temperature = st.number_input(
    "Temperature (°C)",
    min_value=-10.0,
    max_value=60.0,
    value=23.0,
    step=0.1
)


humidity = st.number_input(
    "Humidity (%)",
    min_value=0.0,
    max_value=100.0,
    value=55.0,
    step=0.1
)


rainfall = st.number_input(
    "Rainfall (mm)",
    min_value=0.0,
    max_value=500.0,
    value=90.0,
    step=0.1
)


soil_pH = st.number_input(
    "Soil pH",
    min_value=0.0,
    max_value=14.0,
    value=6.8,
    step=0.1
)


# ==========================================
# PREDICTION
# ==========================================

if st.button("🔍 Predict Disease"):

    # Create input DataFrame
    input_data = pd.DataFrame(
        [[
            temperature,
            humidity,
            rainfall,
            soil_pH
        ]],
        columns=[
            "temperature",
            "humidity",
            "rainfall",
            "soil_pH"
        ]
    )


    # ======================================
    # MAKE PREDICTION
    # ======================================

    prediction = model.predict(
        input_data
    )[0]


    # ======================================
    # DISPLAY RESULT
    # ======================================

st.subheader("Prediction Result")

# 0 = Healthy
if prediction == 0:

    st.success(
        "🌱 The plant is predicted to be HEALTHY."
    )

# 1 = Diseased
elif prediction == 1:

    st.error(
        "⚠️ The plant is predicted to be DISEASED."
    )

else:

    st.warning(
        f"Unknown prediction returned: {prediction}"
    )