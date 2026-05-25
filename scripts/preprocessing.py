import os
import pandas as pd
import joblib

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler
)

# -----------------------------
# Create processed folder
# -----------------------------
os.makedirs("data/processed", exist_ok=True)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv(
    "data/raw/synthetic_food_dataset_imbalanced.csv"
)

print("\n========== ORIGINAL DATASET SHAPE ==========")
print(df.shape)

# -----------------------------
# Remove Duplicates
# -----------------------------
df.drop_duplicates(inplace=True)

print("\n========== AFTER REMOVING DUPLICATES ==========")
print(df.shape)

# -----------------------------
# Handle Missing Values
# Fill numerical columns with median
# -----------------------------
numeric_columns = df.select_dtypes(
    include=['float64', 'int64']
).columns

for column in numeric_columns:
    df[column] = df[column].fillna(
        df[column].median()
    )

print("\n========== MISSING VALUES AFTER CLEANING ==========")
print(df.isnull().sum())

# -----------------------------
# Convert Boolean to Integer
# -----------------------------
df["Is_Vegan"] = df["Is_Vegan"].astype(int)
df["Is_Gluten_Free"] = df["Is_Gluten_Free"].astype(int)

# -----------------------------
# Encode Categorical Features
# -----------------------------
meal_encoder = LabelEncoder()
prep_encoder = LabelEncoder()

df["Meal_Type"] = meal_encoder.fit_transform(
    df["Meal_Type"]
)

df["Preparation_Method"] = prep_encoder.fit_transform(
    df["Preparation_Method"]
)

# -----------------------------
# Encode Target Column
# -----------------------------
target_encoder = LabelEncoder()

df["Food_Name"] = target_encoder.fit_transform(
    df["Food_Name"]
)

# -----------------------------
# Feature Scaling
# -----------------------------
feature_columns = df.drop(
    columns=["Food_Name"]
).columns

scaler = StandardScaler()

df[feature_columns] = scaler.fit_transform(
    df[feature_columns]
)

# Save encoders
joblib.dump(
    target_encoder,
    "models/target_label_encoder.pkl"
)

joblib.dump(
    meal_encoder,
    "models/meal_type_encoder.pkl"
)

joblib.dump(
    prep_encoder,
    "models/preparation_method_encoder.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("\nEncoders and scaler saved successfully.")

# -----------------------------
# Save Processed Dataset
# -----------------------------
processed_path = (
    "data/processed/processed_food_data.csv"
)

df.to_csv(processed_path, index=False)

print("\n========== PREPROCESSING COMPLETED ==========")

print("\nProcessed Dataset Shape:")
print(df.shape)

print("\nProcessed Dataset Saved At:")
print(processed_path)

print("\n========== FIRST 5 ROWS ==========")
print(df.head())