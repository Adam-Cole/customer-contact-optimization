from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.base import clone
from sklearn.pipeline import Pipeline
import pandas as pd
import numpy as np
import pickle

def calculate_profit(y_true, y_prob, balances, threshold=0.3, contact_cost=10, return_rate=0.04):
    total_profit = 0.0
    contacts = 0

    for actual, prob, balance in zip(y_true, y_prob, balances):
        expected_utility = (prob * return_rate * balance) - contact_cost

        if prob >= threshold and expected_utility > 0:
            contacts += 1
            if actual == 1:
                total_profit += (return_rate * balance) - contact_cost
            else:
                total_profit -= contact_cost

    return total_profit, contacts

def specificity_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0

def evaluate_models(models, X, y, metric="accuracy", threshold=0.3):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, model in models.items():
        fold_scores = []

        for train_idx, val_idx in skf.split(X, y):
            X_train_fold = X.iloc[train_idx]
            X_val_fold = X.iloc[val_idx]
            y_train_fold = y.iloc[train_idx]
            y_val_fold = y.iloc[val_idx]

            model_clone = clone(model)
            model_clone.fit(X_train_fold, y_train_fold)

            y_prob = model_clone.predict_proba(X_val_fold)[:, 1]
            y_pred = (y_prob >= threshold).astype(int)

            if metric == "accuracy":
                score = accuracy_score(y_val_fold, y_pred)

            elif metric == "recall":
                score = recall_score(y_val_fold, y_pred, zero_division=0)

            elif metric == "f1":
                score = f1_score(y_val_fold, y_pred, zero_division=0)

            elif metric == "specificity":
                score = specificity_score(y_val_fold, y_pred)

            elif metric == "profit":
                balances = X_val_fold["balance"]
                score, _ = calculate_profit(y_val_fold, y_prob, balances, threshold=threshold)

            else:
                raise ValueError(f"Unsupported metric: {metric}")

            fold_scores.append(score)

        average_score = np.mean(fold_scores)
        results[name] = average_score

        if metric == "profit":
            print(f"{name} Average Validation Profit: ${average_score:,.2f}")
        else:
            print(f"{name} Average Validation {metric.capitalize()}: {average_score:.4f}")

    best_model_name = max(results, key=results.get)
    return best_model_name, results

def tune_model(model_name, model, X_train, y_train, scoring="accuracy"):
    param_grids = {
        "KNN": {
            "model__n_neighbors": [5, 10, 15],
            "model__weights": ["uniform", "distance"]
        },
        "Logistic Regression": {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs", "liblinear"]
        },
        "Decision Tree": {
            "model__max_depth": [10, 20, None],
            "model__min_samples_split": [2, 5, 10]
        },
        "Random Forest": {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [10, 20, None],
            "model__min_samples_split": [2, 5, 10]
        }
    }

    param_grid = param_grids.get(model_name)

    if not param_grid:
        print(f"No tuning parameters found for model {model_name}. Fitting without tuning.")
        model.fit(X_train, y_train)
        return model

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring=scoring,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)
    print(f"Best parameters for {model_name}: {grid_search.best_params_}")
    return grid_search.best_estimator_

# def calculate_profit(dataset, contact_customers):
#     # Filter the dataset to only include customers flagged for contact
#     curated_customers = dataset[contact_customers == 1]
    
#     # Calculate total cost: $10 per contacted customer
#     total_cost = len(curated_customers) * 10
    
#     # Calculate revenue from successful calls
#     total_revenue = 0
#     for _, row in curated_customers.iterrows():
#         if row['success'] == 1:
#             payout = max(0, row['balance'] * 0.04)  # 4% payout for successful contact with positive balance
#             total_revenue += payout
    
#     # Calculate net profit
#     net_profit = total_revenue - total_cost
#     return net_profit

def identify_customers(data: pd.DataFrame):
    # Split data into train and test
    x_train, x_test, y_train, y_test = train_test_split(data, y, test_size=0.2, random_state=456)
    
    # Create pipeline with standardization and model evaluation
    models = {
        'KNN': KNeighborsClassifier(),
        'Logistic Regression': LogisticRegression(solver='lbfgs', max_iter=1000, class_weight='balanced'),
        'Decision Tree': DecisionTreeClassifier(),
        'Random Forest': RandomForestClassifier(class_weight='balanced')
    }
    
    best_model = None
    best_score = 0
    for name, model in models.items():
        pipeline = Pipeline([('scaler', StandardScaler()), ('model', model)])
        scores = cross_val_score(pipeline, x_train, y_train, cv=5, scoring='accuracy')
        avg_score = scores.mean()
        print(f"{name} Cross-Validation Accuracy: {avg_score:.2f}")
        if avg_score > best_score:
            best_score = avg_score
            best_model = model

    # Tune the best model
    tuned_model = tune_model(best_model, x_train, y_train)
    tuned_pipeline = Pipeline([('scaler', StandardScaler()), ('model', tuned_model)])
    tuned_pipeline.fit(x_train, y_train)
    
    # Save the model
    with open('modelpickle.pkl', 'wb') as file:
        pickle.dump(tuned_pipeline, file)

    # Display feature importances if available used for Q3 to see what attributes were the most positively important,
    #negatively important, and close to 0, indicating irrelevance for the result.
    feature_names = data.columns
    display_feature_importance(tuned_model, feature_names)

    # Get probabilities on the test set
    y_proba = tuned_pipeline.predict_proba(x_test)[:, 1]

    # Define custom threshold (e.g., 0.3 or 0.4)
    threshold = 0.3

    # Apply threshold to make predictions
    y_pred_custom_threshold = (y_proba >= threshold).astype(int)

    # Accuracy
    test_accuracy = accuracy_score(y_test, y_pred_custom_threshold)
    print(f"{tuned_model.__class__.__name__} Test Accuracy after tuning with threshold {threshold}: {test_accuracy:.2f}")

    # Sensitivity
    test_recall = recall_score(y_test, y_pred_custom_threshold)
    print(f"{tuned_model.__class__.__name__} Test Sensitivity after tuning with threshold {threshold}: {test_recall:.2f}")

    # Specificity
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_custom_threshold).ravel()
    test_specificity = tn / (tn + fp)
    print(f"{tuned_model.__class__.__name__} Test Specificity after tuning with threshold {threshold}: {test_specificity:.2f}")

    # Contact decision based on expected utility
    contact_cost = 10  # Cost per contact
    if hasattr(tuned_model, "predict_proba"):
        probabilities = tuned_pipeline.predict_proba(data)[:, 1]
        balances = data['balance']  # Assuming 'balance' is a feature in the data
        # Calculate expected utility for each customer
        expected_revenues = probabilities * (0.04 * balances)  # Expected revenue if contacted
        expected_utilities = expected_revenues - contact_cost  # Expected utility (profit or loss)

        # Contact decision: only contact if expected utility is positive
        contact_decision = (expected_utilities > 0).astype(int)
    else:
        # Use hard predictions if no probabilities are available (less ideal)
        contact_decision = tuned_pipeline.predict(data)
    
    print("Total contacts to make:", np.sum(contact_decision))
    return contact_decision

# Function to display feature importance
def display_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        for feature, importance in zip(feature_names, importances):
            print(f"Feature: {feature}, Importance: {importance:.4f}")
    elif hasattr(model, "coef_"):
        coefficients = model.coef_[0]
        for feature, coef in zip(feature_names, coefficients):
            print(f"Feature: {feature}, Coefficient: {coef:.4f}")
    else:
        print("Feature importance is not available for this model type.")

# Function to calculate the profit if all customers are contacted for Q2 answer
# set up to not penalize the caller for making a sale that leads to a negative 
# commission. Negative commissions just accrue the $10 calling fee.
def CallAll(dataset):
    total_amount = 0
    
    for _, row in dataset.iterrows():
        total_amount -= 10  # Deduct $10 cost for each call
        if row['success'] == 1:
            payout = max(0, row['balance'] * 0.04)  # 4% payout if successful
            total_amount += payout
    
    return total_amount

# Load data and run main logic
if __name__ == '__main__':
    # --- Load dataset ---
    dataset = pd.read_csv("data/3625_assign2_data_train.csv")

    X = dataset.drop("success", axis=1)
    y = dataset["success"]

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Define models ---
    models = {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier())
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ]),
        "Decision Tree": Pipeline([
            ("model", DecisionTreeClassifier(random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("model", RandomForestClassifier(random_state=42))
        ])
    }

    # --- User selects metric ---
    print("\nSelect model selection criterion:")
    print("1. Accuracy")
    print("2. Profit")
    print("3. Recall")
    print("4. Specificity")
    print("5. F1 Score")

    choice = input("Enter choice (1-5): ").strip()

    metric_map = {
        "1": "accuracy",
        "2": "profit",
        "3": "recall",
        "4": "specificity",
        "5": "f1"
    }

    selection_metric = metric_map.get(choice, "accuracy")
    print(f"\nUsing selection metric: {selection_metric}\n")

    # --- Evaluate models ---
    best_model_name, results = evaluate_models(
        models,
        X_train,
        y_train,
        metric=selection_metric,
        threshold=0.3
    )

    print(f"\nBest model based on {selection_metric}: {best_model_name}")

    # --- Get best model object ---
    best_model = models[best_model_name]

    # --- Choose tuning metric ---
    tuning_metric_map = {
        "accuracy": "accuracy",
        "recall": "recall",
        "f1": "f1",
        "specificity": "accuracy",
        "profit": "accuracy"
    }

    tuning_scoring = tuning_metric_map.get(selection_metric, "accuracy")

    # --- Tune best model ---
    tuned_model = tune_model(
        best_model_name,
        best_model,
        X_train,
        y_train,
        scoring=tuning_scoring
    )

    # --- Save trained model ---
    filename = f"model_{best_model_name.replace(' ', '_').lower()}.pkl"

    with open(filename, "wb") as f:
        pickle.dump(tuned_model, f)

    print(f"\nModel saved as {filename}")

    # --- Evaluate on test set ---
    y_prob = tuned_model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.3).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    specificity = tn / (tn + fp)

    print(f"\nTest Accuracy: {accuracy:.2f}")
    print(f"Test Recall (Sensitivity): {recall:.2f}")
    print(f"Test Specificity: {specificity:.2f}")

    balances = X_test["balance"]

    total_profit, contacts = calculate_profit(
        y_test,
        y_prob,
        balances,
        threshold=0.3
    )

    print(f"\nTotal contacts to make: {contacts}")
    print(f"Profit after curating customers = ${total_profit:,.2f}")