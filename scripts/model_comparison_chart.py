import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load Results
# -----------------------------
df = pd.read_csv(
    "models/model_results.csv"
)

# -----------------------------
# Sort Values
# -----------------------------
df = df.sort_values(
    by="Accuracy",
    ascending=True
)

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(10, 6))

bars = plt.barh(
    df["Model"],
    df["Accuracy"]
)

# -----------------------------
# Labels
# -----------------------------
plt.xlabel("Accuracy")
plt.ylabel("Models")
plt.title("Model Accuracy Comparison")

# -----------------------------
# Add Accuracy Text
# -----------------------------
for bar in bars:

    width = bar.get_width()

    plt.text(
        width,
        bar.get_y() + bar.get_height()/2,
        f"{width:.4f}",
        va='center'
    )

# -----------------------------
# Save Figure
# -----------------------------
plt.tight_layout()

plt.savefig(
    "images/model_accuracy_comparison.png"
)

plt.show()

print(
    "\nModel comparison chart saved successfully."
)