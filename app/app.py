import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Load Model and Encoders
# -----------------------------
model = joblib.load(
    "models/SVM.pkl"
)

target_encoder = joblib.load(
    "models/target_label_encoder.pkl"
)

meal_encoder = joblib.load(
    "models/meal_type_encoder.pkl"
)

prep_encoder = joblib.load(
    "models/preparation_method_encoder.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

# -----------------------------
# App Title
# -----------------------------
st.title("NutriClass - Food Classification")

st.write(
    "Predict food name using nutritional values"
)

# -----------------------------
# User Inputs
# -----------------------------
calories = st.number_input("Calories", 0.0, 2000.0, 300.0)
protein = st.number_input("Protein", 0.0, 100.0, 15.0)
fat = st.number_input("Fat", 0.0, 100.0, 10.0)
carbs = st.number_input("Carbs", 0.0, 200.0, 40.0)
sugar = st.number_input("Sugar", 0.0, 100.0, 5.0)
fiber = st.number_input("Fiber", 0.0, 50.0, 4.0)
sodium = st.number_input("Sodium", 0.0, 5000.0, 500.0)
cholesterol = st.number_input("Cholesterol", 0.0, 500.0, 40.0)

glycemic_index = st.number_input(
    "Glycemic Index",
    0.0,
    300.0,
    60.0
)

water_content = st.number_input(
    "Water Content",
    0.0,
    300.0,
    45.0
)

serving_size = st.number_input(
    "Serving Size",
    0.0,
    1000.0,
    200.0
)

meal_type = st.selectbox(
    "Meal Type",
    ["breakfast", "lunch", "dinner", "snack"]
)

prep_method = st.selectbox(
    "Preparation Method",
    ["baked", "fried", "grilled", "raw"]
)

is_vegan = st.checkbox("Is Vegan")
is_gluten_free = st.checkbox("Is Gluten Free")

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict Food"):

    input_data = pd.DataFrame([{

        "Calories": calories,
        "Protein": protein,
        "Fat": fat,
        "Carbs": carbs,
        "Sugar": sugar,
        "Fiber": fiber,
        "Sodium": sodium,
        "Cholesterol": cholesterol,
        "Glycemic_Index": glycemic_index,
        "Water_Content": water_content,
        "Serving_Size": serving_size,
        "Meal_Type": meal_encoder.transform(
            [meal_type]
        )[0],
        "Preparation_Method": prep_encoder.transform(
            [prep_method]
        )[0],
        "Is_Vegan": int(is_vegan),
        "Is_Gluten_Free": int(is_gluten_free)

    }])

    # Scale Input
    input_scaled = pd.DataFrame(
        scaler.transform(input_data),
        columns=input_data.columns
    )

    # Prediction
    prediction = model.predict(input_scaled)

    predicted_food = (
        target_encoder.inverse_transform(prediction)
    )

    # Display Result
    st.success(
        f"Predicted Food: {predicted_food[0]}"
    )