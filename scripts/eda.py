import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Create images folder if not exists
# -----------------------------
os.makedirs("images", exist_ok=True)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/raw/synthetic_food_dataset_imbalanced.csv")

# -----------------------------
# Basic Dataset Information
# -----------------------------
print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

print("\n========== DATASET INFO ==========\n")
print(df.info())

print("\n========== DATASET SHAPE ==========\n")
print(df.shape)

print("\n========== COLUMN NAMES ==========\n")
print(df.columns)

print("\n========== STATISTICAL SUMMARY ==========\n")
print(df.describe())

# -----------------------------
# Missing Values
# -----------------------------
print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

# -----------------------------
# Duplicate Values
# -----------------------------
print("\n========== DUPLICATE ROWS ==========\n")
print(df.duplicated().sum())

# -----------------------------
# Class Distribution
# -----------------------------
target_column = df.columns[-1]

print("\n========== CLASS DISTRIBUTION ==========\n")
print(df[target_column].value_counts())

# -----------------------------
# Plot Class Distribution
# -----------------------------
plt.figure(figsize=(12, 6))
sns.countplot(x=df[target_column])
plt.title("Food Class Distribution")
plt.xticks(rotation=90)
plt.tight_layout()

plt.savefig("images/class_distribution.png")
plt.show()

# -----------------------------
# Correlation Heatmap
# -----------------------------
numeric_df = df.select_dtypes(include=['number'])

plt.figure(figsize=(12, 8))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")

plt.title("Correlation Heatmap")
plt.tight_layout()

plt.savefig("images/correlation_heatmap.png")
plt.show()

# -----------------------------
# Histograms for Numerical Features
# -----------------------------
numeric_df.hist(figsize=(15, 10), bins=20)

plt.tight_layout()

plt.savefig("images/numerical_feature_histograms.png")
plt.show()

# -----------------------------
# Boxplots for Outlier Detection
# -----------------------------
for column in numeric_df.columns:
    plt.figure(figsize=(8, 4))

    sns.boxplot(x=df[column])

    plt.title(f"Boxplot - {column}")

    plt.tight_layout()

    plt.savefig(f"images/boxplot_{column}.png")

    plt.show()

print("\nEDA COMPLETED SUCCESSFULLY")