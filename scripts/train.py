import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from xgboost import XGBClassifier

# -----------------------------
# Create models folder
# -----------------------------
os.makedirs("models", exist_ok=True)

# -----------------------------
# Load Processed Dataset
# -----------------------------
df = pd.read_csv(
    "data/processed/processed_food_data.csv"
)

# -----------------------------
# Split Features and Target
# -----------------------------
X = df.drop(columns=["Food_Name"])
y = df["Food_Name"]

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT COMPLETED ==========")
print("X_train Shape:", X_train.shape)
print("X_test Shape :", X_test.shape)

# -----------------------------
# Define Models
# -----------------------------
models = {

    "Logistic Regression": LogisticRegression(
        max_iter=5000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(),

    "SVM": SVC(),

    "XGBoost": XGBClassifier(
        eval_metric='mlogloss',
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}

# -----------------------------
# Train and Evaluate Models
# -----------------------------
results = []

for model_name, model in models.items():

    print(f"\n========== TRAINING {model_name} ==========")

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print(f"{model_name} Accuracy: {accuracy:.4f}")

    # Save Result
    results.append({
        "Model": model_name,
        "Accuracy": accuracy
    })

    # Save Model
    model_path = (
        f"models/{model_name.replace(' ', '_')}.pkl"
    )

    joblib.dump(model, model_path)

    print(f"Saved: {model_path}")

# -----------------------------
# Results DataFrame
# -----------------------------
results_df = pd.DataFrame(results)

# Sort by Accuracy
results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df)

# -----------------------------
# Save Results
# -----------------------------
results_df.to_csv(
    "models/model_results.csv",
    index=False
)

print("\nModel comparison saved successfully.")