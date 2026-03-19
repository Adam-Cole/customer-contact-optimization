# Customer Contact Optimization (Machine Learning)

This project implements a complete machine learning pipeline to optimize customer contact decisions for a marketing campaign. It combines model selection, hyperparameter tuning, profit-based decision making, and synthetic data generation into a cohesive workflow.

---

## Overview

The goal of this project is to determine:

> **Which customers should be contacted to maximize expected profit?**

The system trains multiple machine learning models on historical campaign data, selects the best model based on a user-defined metric, and uses it to predict whether contacting new customers is financially worthwhile.

---

## Features

- Compare multiple ML models:
  - K-Nearest Neighbors (KNN)
  - Logistic Regression
  - Decision Tree
  - Random Forest
- User-selectable evaluation metric:
  - Accuracy
  - Profit
  - Recall
  - Specificity
  - F1 Score
- Hyperparameter tuning using GridSearchCV
- Profit-based decision logic
- Model persistence using pickle
- Prediction pipeline for new customer data
- Synthetic dataset generator with customizable size and naming

---

## Project Structure


.
├── main.py # Train, evaluate, and save model
├── customer_contact_predictor.py # Load model and predict on new data
├── random_dataset_generator.py # Generate synthetic datasets
├── model_*.pkl # Saved trained models
├── README.md
└── data/
├── 3625_assign2_data_train.csv
└── new_customers.csv


---

## Machine Learning Workflow

### 1. Model Training (`main.py`)

- Loads training dataset
- Splits into training and test sets
- Evaluates models using 5-fold cross-validation
- Selects the best model based on user-selected metric
- Tunes hyperparameters
- Saves the trained model

Example prompt:


Select model selection criterion:

Accuracy

Profit

Recall

Specificity

F1 Score


---

### 2. Model Saving

Models are saved automatically with descriptive names:


model_random_forest.pkl
model_logistic_regression.pkl
model_knn.pkl
model_decision_tree.pkl


---

### 3. Prediction on New Data (`customer_contact_predictor.py`)

- Loads a saved model
- Accepts new customer data
- Predicts success probabilities
- Calculates expected profit
- Recommends which customers to contact
- Outputs results to CSV

The system computes:


Expected Utility = (Probability × 0.04 × Balance) − 10


Customers are contacted only if:


Expected Utility > 0


---

### 4. Dataset Generator (`random_dataset_generator.py`)

Generates realistic synthetic datasets with:

- Correct one-hot encoding
- Valid feature distributions
- Customizable size and filename

Example prompts:


How many rows to generate? (default 1000): 500
Enter custom name (or press Enter to auto-name): test_batch


Example output:


data/test_batch.csv


---

## How to Run

### 1. Install dependencies


pip install pandas numpy scikit-learn


---

### 2. Train a model


python main.py


---

### 3. Generate test data (optional)


python random_dataset_generator.py


---

### 4. Run predictions on new data


python customer_contact_predictor.py


---

## Input Data Requirements

New datasets must:

- Match training feature columns exactly
- Use one-hot encoding for categorical variables
- Exclude the `success` column

---

## Output

Prediction results include:

- Predicted probability of success
- Expected utility (profit)
- Contact recommendation (0 or 1)

Example output file:


predictions_from_model_random_forest.csv


---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Machine Learning Pipelines
- Cross Validation
- Hyperparameter Optimization

---

## Key Concepts Demonstrated

- Model selection based on different metrics
- Business-driven machine learning (profit optimization)
- Pipeline-based preprocessing and modeling
- Model persistence and reuse
- Synthetic data generation
- End-to-end ML workflow design

---

## Author

**Adam Cole**  
Mount Royal University  
COMP 3625 – Artificial Intelligence  

GitHub: https://github.com/Adam-Cole

---

## Notes

This project emphasizes aligning machine learning decisions with real-world business objectives, demonstrating how different evaluation metrics can lead to different model choices and outcomes.