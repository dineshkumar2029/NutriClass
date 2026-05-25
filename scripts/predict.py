import joblib
import pandas as pd

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load(
    "models/SVM.pkl"
)

# -----------------------------
# Load Encoders and Scaler
# -----------------------------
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
# Sample Input
# -----------------------------
sample_data = {

    "Calories": 300,
    "Protein": 15,
    "Fat": 12,
    "Carbs": 35,
    "Sugar": 5,
    "Fiber": 4,
    "Sodium": 500,
    "Cholesterol": 40,
    "Glycemic_Index": 60,
    "Water_Content": 45,
    "Serving_Size": 200,
    "Meal_Type": "lunch",
    "Preparation_Method": "baked",
    "Is_Vegan": False,
    "Is_Gluten_Free": False
}

# -----------------------------
# Convert to DataFrame
# -----------------------------
input_df = pd.DataFrame([sample_data])

# -----------------------------
# Encode Categorical Features
# -----------------------------
input_df["Meal_Type"] = meal_encoder.transform(
    input_df["Meal_Type"]
)

input_df["Preparation_Method"] = prep_encoder.transform(
    input_df["Preparation_Method"]
)

# -----------------------------
# Convert Boolean
# -----------------------------
input_df["Is_Vegan"] = input_df["Is_Vegan"].astype(int)

input_df["Is_Gluten_Free"] = (
    input_df["Is_Gluten_Free"].astype(int)
)

# -----------------------------
# Scale Input
# -----------------------------
input_scaled = pd.DataFrame(
    scaler.transform(input_df),
    columns=input_df.columns
)

# -----------------------------
# Prediction
# -----------------------------
prediction = model.predict(input_scaled)

# -----------------------------
# Decode Prediction
# -----------------------------
predicted_food = target_encoder.inverse_transform(
    prediction
)

print("\n========== FOOD PREDICTION ==========")

print(
    f"\nPredicted Food: {predicted_food[0]}"
)