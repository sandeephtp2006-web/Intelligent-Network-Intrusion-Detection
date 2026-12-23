import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt



os.makedirs("results/models", exist_ok=True)
os.makedirs("results/graphs", exist_ok=True)


device = torch.device("cpu")

print("\n========== PYTORCH NEURAL NETWORK ==========")
print("Computing device:", device)



train_data = pd.read_csv("datasets/Train.csv")
test_data = pd.read_csv("datasets/Test.csv")

print("\nTraining dataset:", train_data.shape)
print("Testing dataset:", test_data.shape)


X_train = train_data.drop(
    columns=["label", "attack_type"]
)

y_train = train_data["label"]

X_test = test_data.drop(
    columns=["label", "attack_type"]
)

y_test = test_data["label"]

# Keep identical feature order
X_test = X_test[X_train.columns]

# Convert features to NumPy arrays
X_train = X_train.to_numpy(dtype=np.float32)
X_test = X_test.to_numpy(dtype=np.float32)

y_train = y_train.to_numpy(dtype=np.int64)
y_test = y_test.to_numpy(dtype=np.int64)

print("\nNumber of input features:", X_train.shape[1])



print("\n========== FEATURE SCALING ==========")

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train).astype(np.float32)

X_test = scaler.transform(X_test).astype(np.float32)

print("Feature scaling completed!")

# Save scaler for future predictions
joblib.dump(
    scaler,
    "results/models/neural_network_scaler.pkl"
)



X_train_tensor = torch.tensor(X_train)
y_train_tensor = torch.tensor(y_train)

X_test_tensor = torch.tensor(X_test)
y_test_tensor = torch.tensor(y_test)

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)


class IntrusionDetectionNN(nn.Module):

    def __init__(self, input_features):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_features, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        return self.network(x)


model = IntrusionDetectionNN(
    input_features=X_train.shape[1]
).to(device)

print("\nNeural network created successfully!")

print(model)


criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)



print("\n========== NEURAL NETWORK TRAINING ==========")

epochs = 15

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for features, labels in train_loader:

        features = features.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {average_loss:.4f}"
    )

print("\nNeural network training completed!")


print("\n========== NEURAL NETWORK TESTING ==========")

model.eval()

with torch.no_grad():

    test_outputs = model(
        X_test_tensor.to(device)
    )

    probabilities = torch.sigmoid(test_outputs)

    predictions = (
        probabilities >= 0.5
    ).int().cpu().numpy().flatten()



accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)

print("\n========== NEURAL NETWORK RESULTS ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1 Score:", round(f1 * 100, 2), "%")


print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        predictions,
        target_names=["Normal", "Attack"],
        zero_division=0
    )
)



cm = confusion_matrix(
    y_test,
    predictions
)

print("\nConfusion Matrix:")
print(cm)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Attack"]
).plot(cmap="Purples")

plt.title("PyTorch Neural Network Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "results/graphs/neural_network_confusion_matrix.png"
)

plt.show()


torch.save(
    model.state_dict(),
    "results/models/neural_network.pth"
)

print("\nNeural network model saved successfully!")



nn_results = pd.DataFrame({
    "Model": ["PyTorch Neural Network"],
    "Accuracy": [accuracy * 100],
    "Precision": [precision * 100],
    "Recall": [recall * 100],
    "F1 Score": [f1 * 100]
})

nn_results.to_csv(
    "results/neural_network_results.csv",
    index=False
)

print("\nNeural network results saved successfully!")

print("\n========== PART 3 COMPLETED ==========")
