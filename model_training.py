import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


os.makedirs("results/models", exist_ok=True)
os.makedirs("results/graphs", exist_ok=True)



train_data = pd.read_csv("datasets/Train.csv")
test_data = pd.read_csv("datasets/Test.csv")

print("\n========== DATASETS LOADED ==========")

print("Training dataset shape:", train_data.shape)
print("Testing dataset shape:", test_data.shape)


X_train = train_data.drop(
    columns=["label", "attack_type"]
)

y_train = train_data["label"]

X_test = test_data.drop(
    columns=["label", "attack_type"]
)

y_test = test_data["label"]

X_test = X_test[X_train.columns]

print("\n========== FEATURE PREPARATION ==========")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)

print("\nFeature preparation completed.")



print("\n========== RANDOM FOREST TRAINING ==========")

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest model...")

# Train the model
rf_model.fit(X_train, y_train)

print("Random Forest training completed!")

# Make predictions
rf_predictions = rf_model.predict(X_test)

print("Predictions generated successfully!")





print("\n========== RANDOM FOREST EVALUATION ==========")

# Calculate evaluation metrics
rf_accuracy = accuracy_score(y_test, rf_predictions)

rf_precision = precision_score(
    y_test, rf_predictions, zero_division=0
)

rf_recall = recall_score(
    y_test, rf_predictions, zero_division=0
)

rf_f1 = f1_score(
    y_test, rf_predictions, zero_division=0
)

# Display results
print("\nRandom Forest Performance:")

print("Accuracy:", round(rf_accuracy * 100, 2), "%")
print("Precision:", round(rf_precision * 100, 2), "%")
print("Recall:", round(rf_recall * 100, 2), "%")
print("F1 Score:", round(rf_f1 * 100, 2), "%")

# Generate confusion matrix
rf_cm = confusion_matrix(y_test, rf_predictions)

print("\nConfusion Matrix:")
print(rf_cm)

# Plot confusion matrix
ConfusionMatrixDisplay(
    confusion_matrix=rf_cm,
    display_labels=["Normal", "Attack"]
).plot(cmap="Blues")

plt.title("Random Forest Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "results/graphs/random_forest_confusion_matrix.png"
)

plt.show()  


print("\n========== DECISION TREE TRAINING ==========")

# Create Decision Tree model
dt_model = DecisionTreeClassifier(
    random_state=42
)

print("Training Decision Tree model...")

# Train the model
dt_model.fit(X_train, y_train)

print("Decision Tree training completed!")

# Generate predictions
dt_predictions = dt_model.predict(X_test)

print("Decision Tree predictions generated!")


print("\n========== DECISION TREE EVALUATION ==========")

# Calculate evaluation metrics
dt_accuracy = accuracy_score(y_test, dt_predictions)

dt_precision = precision_score(
    y_test, dt_predictions, zero_division=0
)

dt_recall = recall_score(
    y_test, dt_predictions, zero_division=0
)

dt_f1 = f1_score(
    y_test, dt_predictions, zero_division=0
)

# Display performance
print("\nDecision Tree Performance:")

print("Accuracy:", round(dt_accuracy * 100, 2), "%")
print("Precision:", round(dt_precision * 100, 2), "%")
print("Recall:", round(dt_recall * 100, 2), "%")
print("F1 Score:", round(dt_f1 * 100, 2), "%")

# Generate confusion matrix
dt_cm = confusion_matrix(y_test, dt_predictions)

print("\nDecision Tree Confusion Matrix:")
print(dt_cm)

# Plot confusion matrix
ConfusionMatrixDisplay(
    confusion_matrix=dt_cm,
    display_labels=["Normal", "Attack"]
).plot(cmap="Greens")

plt.title("Decision Tree Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "results/graphs/decision_tree_confusion_matrix.png"
)

plt.show()







# -----------------------------------------------------
# STEP 9: COMPARE BOTH MACHINE LEARNING MODELS
# -----------------------------------------------------

print("\n========== MODEL COMPARISON ==========")

# Create comparison table
comparison = pd.DataFrame({
    "Model": ["Random Forest", "Decision Tree"],
    "Accuracy": [rf_accuracy * 100, dt_accuracy * 100],
    "Precision": [rf_precision * 100, dt_precision * 100],
    "Recall": [rf_recall * 100, dt_recall * 100],
    "F1 Score": [rf_f1 * 100, dt_f1 * 100]
})

# Display comparison
print("\nModel Performance Comparison:")
print(comparison.round(2).to_string(index=False))

# Save comparison report
comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")


metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(11, 6))

plt.bar(
    x - width/2,
    comparison.iloc[0, 1:],
    width,
    label="Random Forest"
)

plt.bar(
    x + width/2,
    comparison.iloc[1, 1:],
    width,
    label="Decision Tree"
)

plt.xlabel("Evaluation Metrics")
plt.ylabel("Performance (%)")
plt.title("Random Forest vs Decision Tree Performance")

plt.xticks(x, metrics)
plt.ylim(0, 105)

plt.legend()
plt.tight_layout()

plt.savefig(
    "results/graphs/model_comparison.png"
)

plt.show()



joblib.dump(
    rf_model,
    "results/models/random_forest.pkl"
)

joblib.dump(
    dt_model,
    "results/models/decision_tree.pkl"
)

print("\nBoth machine learning models saved successfully!")

print("\n========== PART 2 COMPLETED ==========")




os.makedirs("results/models", exist_ok=True)
os.makedirs("results/graphs", exist_ok=True)