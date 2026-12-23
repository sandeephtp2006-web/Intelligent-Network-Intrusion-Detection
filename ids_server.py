import socketserver
import json
import joblib
import pandas as pd
import torch
import torch.nn as nn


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


print("\n========== IDS SERVER STARTING ==========")

train_data = pd.read_csv("datasets/Train.csv")

X_train = train_data.drop(
    columns=["label", "attack_type"]
)

feature_columns = X_train.columns.tolist()

print("Features loaded:", len(feature_columns))

rf_model = joblib.load(
    "results/models/random_forest.pkl"
)

print("Random Forest loaded successfully!")

dt_model = joblib.load(
    "results/models/decision_tree.pkl"
)

print("Decision Tree loaded successfully!")


device = torch.device("cpu")

nn_scaler = joblib.load(
    "results/models/neural_network_scaler.pkl"
)

nn_model = IntrusionDetectionNN(
    input_features=len(feature_columns)
)

state_dict = torch.load(
    "results/models/neural_network.pth",
    map_location=device
)

nn_model.load_state_dict(state_dict)
nn_model.eval()

print("Neural Network loaded successfully!")
print("Neural Network scaler loaded successfully!")



def predict_intrusion(model_name, received_features):

    # Check that all required features are present
    if not isinstance(received_features, dict):
        raise ValueError("Features must be a JSON object.")

    if set(received_features.keys()) != set(feature_columns):
        raise ValueError("Incorrect or missing feature columns.")

    # Preserve the exact training feature order
    row = {
        column: float(received_features[column])
        for column in feature_columns
    }

    input_data = pd.DataFrame(
        [row],
        columns=feature_columns
    )

    # Random Forest prediction
    if model_name == "random_forest":

        prediction = int(rf_model.predict(input_data)[0])

        class_index = list(rf_model.classes_).index(1)

        probability = float(
            rf_model.predict_proba(input_data)[0][class_index]
        )

    # Decision Tree prediction
    elif model_name == "decision_tree":

        prediction = int(dt_model.predict(input_data)[0])

        class_index = list(dt_model.classes_).index(1)

        probability = float(
            dt_model.predict_proba(input_data)[0][class_index]
        )

    # PyTorch Neural Network prediction
    elif model_name == "neural_network":

        scaled_data = nn_scaler.transform(
            input_data
        )

        tensor_data = torch.tensor(
            scaled_data,
            dtype=torch.float32
        )

        with torch.no_grad():

            output = nn_model(tensor_data)

            probability = float(
                torch.sigmoid(output).item()
            )

            prediction = int(probability >= 0.5)

    else:
        raise ValueError("Unknown model selected.")

    label = "Attack" if prediction == 1 else "Normal"

    return {
        "model": model_name,
        "prediction": prediction,
        "label": label,
        "attack_probability": round(probability * 100, 2)
    }




class IDSRequestHandler(socketserver.StreamRequestHandler):

    def handle(self):

        client_address = self.client_address

        print("\nClient connected:", client_address)

        while True:

            received = self.rfile.readline()

            if not received:
                break

            try:

                request = json.loads(
                    received.decode("utf-8")
                )

                model_name = request.get("model")

                features = request.get("features")

                result = predict_intrusion(
                    model_name,
                    features
                )

                response = {
                    "success": True,
                    "result": result
                }

                print("Prediction:", result["label"])
                print("Model:", model_name)

            except Exception as error:

                response = {
                    "success": False,
                    "error": str(error)
                }

                print("Request error:", error)

            self.wfile.write(
                (json.dumps(response) + "\n").encode("utf-8")
            )

        print("Client disconnected:", client_address)




HOST = "127.0.0.1"
PORT = 5000

class IDSServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


with IDSServer(
    (HOST, PORT),
    IDSRequestHandler
) as server:

    print("\n======================================")
    print(" NETWORK INTRUSION DETECTION SERVER")
    print("======================================")
    print("Server running on:", HOST)
    print("Port:", PORT)
    print("Waiting for client connections...")
    print("Press CTRL + C to stop the server.")

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        print("\nServer stopped.")
