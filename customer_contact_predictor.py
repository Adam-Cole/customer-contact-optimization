import pickle
import pandas as pd

# --- Settings ---
MODEL_OPTIONS = {
    "1": "model_knn.pkl",
    "2": "model_logistic_regression.pkl",
    "3": "model_decision_tree.pkl",
    "4": "model_random_forest.pkl"
}

THRESHOLD = 0.3
CONTACT_COST = 10
RETURN_RATE = 0.04


def load_model():
    print("Select which saved model to load:")
    print("1. KNN")
    print("2. Logistic Regression")
    print("3. Decision Tree")
    print("4. Random Forest")

    choice = input("Enter choice (1-4): ").strip()
    filename = MODEL_OPTIONS.get(choice)

    if not filename:
        print("Invalid choice. Defaulting to Random Forest.")
        filename = "model_random_forest.pkl"

    with open(filename, "rb") as f:
        saved_object = pickle.load(f)

    # Supports either:
    # 1. just the model pipeline
    # 2. a dict like {"model": tuned_model, "columns": [...]}
    if isinstance(saved_object, dict):
        model = saved_object["model"]
        columns = saved_object.get("columns")
    else:
        model = saved_object
        columns = None

    print(f"\nLoaded model: {filename}")
    return model, columns, filename


def main():
    model, columns, filename = load_model()

    # --- Load new data ---
    new_data = pd.read_csv("data/new_customers.csv")

    # Remove target column if present
    if "success" in new_data.columns:
        new_data = new_data.drop("success", axis=1)

    # Reorder columns if saved with the model
    if columns is not None:
        new_data = new_data[columns]

    # --- Predict probabilities ---
    probabilities = model.predict_proba(new_data)[:, 1]

    # --- Calculate expected utility ---
    balances = new_data["balance"]
    expected_utilities = (probabilities * RETURN_RATE * balances) - CONTACT_COST

    # --- Make contact decisions ---
    contact_decisions = (
        (probabilities >= THRESHOLD) & (expected_utilities > 0)
    ).astype(int)

    # --- Save results ---
    results = new_data.copy()
    results["predicted_probability"] = probabilities
    results["expected_utility"] = expected_utilities
    results["contact"] = contact_decisions

    output_filename = f"predictions_from_{filename.replace('.pkl', '')}.csv"
    results.to_csv(output_filename, index=False)

    print("\nPredictions complete.")
    print(f"Total contacts recommended: {results['contact'].sum()}")
    print(f"Saved results to {output_filename}")


if __name__ == "__main__":
    main()