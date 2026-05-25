# NutriClass - Food Classification Using Nutritional Data

## Project Overview

NutriClass is a Machine Learning-based food classification system that predicts the exact food name using nutritional values such as calories, protein, fat, carbohydrates, sugar, fiber, sodium, cholesterol, glycemic index, water content, and serving size.

The project uses multiple machine learning classification algorithms and compares their performance to identify the best-performing model.

---

# Features

- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Handling missing values and duplicates
- Feature scaling and encoding
- Multi-class food classification
- Comparison of multiple ML models
- Model evaluation using classification metrics
- Streamlit web application for live prediction
- Model saving and loading using Joblib

---

# Technologies Used

## Programming Language
- Python

## Libraries
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Streamlit
- Joblib

---

# Project Structure

```text
NutriClass/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── synthetic_food_dataset_imbalanced.csv
│   │
│   └── processed/
│       └── processed_food_data.csv
│
├── images/
│
├── models/
│   ├── Decision_Tree.pkl
│   ├── Gradient_Boosting.pkl
│   ├── KNN.pkl
│   ├── Logistic_Regression.pkl
│   ├── Random_Forest.pkl
│   ├── SVM.pkl
│   ├── XGBoost.pkl
│   ├── model_results.csv
│   ├── scaler.pkl
│   ├── target_label_encoder.pkl
│   ├── meal_type_encoder.pkl
│   └── preparation_method_encoder.pkl
│
├── scripts/
│   ├── check_categories.py
│   ├── eda.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
│
├── requirements.txt
└── README.md
```

---

# Dataset Information

The dataset contains nutritional information about various foods.

## Features

| Feature | Description |
|---|---|
| Calories | Total calories |
| Protein | Protein content |
| Fat | Fat content |
| Carbs | Carbohydrate content |
| Sugar | Sugar content |
| Fiber | Fiber content |
| Sodium | Sodium level |
| Cholesterol | Cholesterol level |
| Glycemic_Index | Glycemic index |
| Water_Content | Water percentage |
| Serving_Size | Serving size |
| Meal_Type | Breakfast/Lunch/Dinner/Snack |
| Preparation_Method | Baked/Fried/Raw/Grilled |
| Is_Vegan | Vegan indicator |
| Is_Gluten_Free | Gluten free indicator |
| Food_Name | Target label |

---

# Exploratory Data Analysis

Performed:
- Dataset inspection
- Missing value analysis
- Duplicate value detection
- Class distribution analysis
- Correlation heatmap
- Outlier visualization using boxplots

Generated visualizations:
- Class distribution plot
- Correlation heatmap
- Histograms
- Boxplots
- Confusion matrix

---

# Data Preprocessing

The preprocessing pipeline includes:

- Removing duplicate rows
- Handling missing values using median imputation
- Label encoding categorical columns
- Converting boolean values to integers
- Feature scaling using StandardScaler

---

# Machine Learning Models Used

The following classification models were trained and evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)
6. XGBoost
7. Gradient Boosting Classifier

---

# Model Performance

| Model | Accuracy |
|---|---|
| SVM | 99.46% |
| Gradient Boosting | 99.33% |
| Random Forest | 99.31% |
| XGBoost | 99.29% |
| Logistic Regression | 99.26% |
| KNN | 99.21% |
| Decision Tree | 98.61% |

## Best Model
- Support Vector Machine (SVM)

---

# Evaluation Metrics

The best model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

## Final SVM Results

| Metric | Score |
|---|---|
| Accuracy | 99.46% |
| Precision | 99.46% |
| Recall | 99.46% |
| F1-Score | 99.46% |

---

# Streamlit Web Application

The project includes an interactive Streamlit application where users can:
- Enter nutritional values
- Select meal type
- Select preparation method
- Predict food name instantly

---

# How to Run the Project

## Step 1 - Clone Repository

```bash
git clone <repository-link>
```

---

## Step 2 - Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 3 - Run EDA

```bash
python scripts/eda.py
```

---

## Step 4 - Run Preprocessing

```bash
python scripts/preprocessing.py
```

---

## Step 5 - Train Models

```bash
python scripts/train.py
```

---

## Step 6 - Evaluate Model

```bash
python scripts/evaluate.py
```

---

## Step 7 - Run Prediction Script

```bash
python scripts/predict.py
```

---

## Step 8 - Launch Streamlit App

```bash
streamlit run app/app.py
```

---

# Application Screenshots

## Streamlit Web App

![Streamlit App](images/streamlit_app.png)

---

## Confusion Matrix

![Confusion Matrix](images/confusion_matrix_svm.png)

---

## Correlation Heatmap

![Heatmap](images/correlation_heatmap.png)

---

## Class Distribution

![Class Distribution](images/class_distribution.png)

## Model Accuracy Comparison

![Model Comparison](images/model_accuracy_comparison.png)

# Future Improvements

- Deploy the application online
- Add recommendation system
- Improve class balancing
- Use deep learning models
- Add real-time nutrition API integration
- Add food image classification

---

# Conclusion

NutriClass successfully demonstrates how machine learning can classify food items using nutritional data. The project achieved excellent classification performance with SVM achieving the highest accuracy of 99.46%.

The project showcases a complete end-to-end machine learning workflow including data preprocessing, feature engineering, model training, evaluation, and deployment using Streamlit.

---

# Author

Dineshkumar