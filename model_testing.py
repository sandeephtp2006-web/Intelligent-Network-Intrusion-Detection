import pandas as pd
import joblib
import os

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("\n========== LOADING TRAINED MODELS ==========")

rf_model = joblib.load(
    "results/models/random_forest.pkl"
)

dt_model = joblib.load(
    "results/models/decision_tree.pkl"
)

print("Random Forest loaded successfully!")
print("Decision Tree loaded successfully!")

# STEP 3: LOAD TESTING DATASET

test_data = pd.read_csv("datasets/Test.csv")

print("\n========== TEST DATA LOADED ==========")

print("Testing dataset shape:", test_data.shape)

# STEP 4: PREPARE FEATURES

X_test = test_data.drop(
    columns=["label", "attack_type"]
)

y_test = test_data["label"]

print("\nFeatures prepared successfully!")
print("Number of testing records:", len(X_test))

# STEP 5: GENERATE PREDICTIONS

print("\n========== GENERATING PREDICTIONS ==========")

rf_predictions = rf_model.predict(X_test)

dt_predictions = dt_model.predict(X_test)

print("Random Forest predictions completed!")
print("Decision Tree predictions completed!")

# STEP 6: DISPLAY MODEL ACCURACY

print("\n========== MODEL TESTING RESULTS ==========")

rf_accuracy = accuracy_score(
    y_test, rf_predictions
)

dt_accuracy = accuracy_score(
    y_test, dt_predictions
)

print(
    "Random Forest Accuracy:",
    round(rf_accuracy * 100, 2), "%"
)

print(
    "Decision Tree Accuracy:",
    round(dt_accuracy * 100, 2), "%"
)

# STEP 7: CLASSIFICATION REPORT

print("\n========== RANDOM FOREST REPORT ==========")

print(
    classification_report(
        y_test,
        rf_predictions,
        target_names=["Normal", "Attack"],
        zero_division=0
    )
)

print("\n========== DECISION TREE REPORT ==========")

print(
    classification_report(
        y_test,
        dt_predictions,
        target_names=["Normal", "Attack"],
        zero_division=0
    )
)

# STEP 8: CREATE PREDICTION REPORT

results = pd.DataFrame({
    "Actual Label": y_test,
    "Random Forest Prediction": rf_predictions,
    "Decision Tree Prediction": dt_predictions
})

results["Actual Traffic"] = results[
    "Actual Label"
].map({0: "Normal", 1: "Attack"})

results["Random Forest Result"] = results[
    "Random Forest Prediction"
].map({0: "Normal", 1: "Attack"})

results["Decision Tree Result"] = results[
    "Decision Tree Prediction"
].map({0: "Normal", 1: "Attack"})

# STEP 9: SAVE PREDICTION RESULTS

os.makedirs("results", exist_ok=True)

results.to_csv(
    "results/prediction_results.csv",
    index=False
)

print("\nPrediction results saved successfully!")

# STEP 10: DISPLAY SAMPLE PREDICTIONS

print("\n========== SAMPLE PREDICTIONS ==========")

print(
    results[
        [
            "Actual Traffic",
            "Random Forest Result",
            "Decision Tree Result"
        ]
    ].head(10).to_string(index=False)
)

print("\n========== PART 3 TESTING COMPLETED ==========")
