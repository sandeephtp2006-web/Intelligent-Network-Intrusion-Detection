import socket
import json
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)




HOST = "127.0.0.1"
PORT = 5000



print("\n========== IDS CLIENT STARTING ==========")

train_data = pd.read_csv("datasets/Train.csv")
test_data = pd.read_csv("datasets/Test.csv")

# Use the same feature order as model training
feature_columns = train_data.drop(
    columns=["label", "attack_type"]
).columns.tolist()

X_test = test_data.drop(
    columns=["label", "attack_type"]
)

X_test = X_test[feature_columns]

print("Testing dataset loaded successfully!")
print("Total test records:", len(X_test))



print("\n========== SELECT MODEL ==========")

print("1. Random Forest")
print("2. Decision Tree")
print("3. PyTorch Neural Network")

choice = input("\nEnter your choice (1-3): ").strip()

models = {
    "1": "random_forest",
    "2": "decision_tree",
    "3": "neural_network"
}

if choice not in models:
    print("Invalid selection. Please choose 1, 2 or 3.")
    raise SystemExit

selected_model = models[choice]

print("\nSelected model:", selected_model)



try:
    number_of_records = int(
        input("\nHow many records should be tested? (1-100): ")
    )
except ValueError:
    print("Please enter a valid number.")
    raise SystemExit

if not 1 <= number_of_records <= 100:
    print("Please enter a number between 1 and 100.")
    raise SystemExit

number_of_records = min(
    number_of_records,
    len(X_test)
)



print("\n========== CONNECTING TO IDS SERVER ==========")

try:

    with socket.create_connection(
        (HOST, PORT),
        timeout=10
    ) as client_socket:

        print("Connected to IDS server successfully!")

        # Read server responses one line at a time
        with client_socket.makefile(
            "r",
            encoding="utf-8"
        ) as server_reader:

            attack_count = 0
            normal_count = 0
            
            
           

           
            print("\n========== INTRUSION DETECTION RESULTS ==========")

            for index in range(number_of_records):

                row = X_test.iloc[index]

                features = {
                    column: float(row[column])
                    for column in feature_columns
                }

                request = {
                    "model": selected_model,
                    "features": features
                }

                # Send JSON request to server
                message = json.dumps(request) + "\n"

                client_socket.sendall(
                    message.encode("utf-8")
                )

                # Receive prediction
                response_line = server_reader.readline()

                if not response_line:
                    print("Server disconnected unexpectedly.")
                    break

                response = json.loads(response_line)

                if not response.get("success"):
                    print(
                        f"Record {index + 1}: "
                        f"Error - {response.get('error')}"
                    )
                    continue

                result = response["result"]

                prediction = result["label"]
                probability = result["attack_probability"]

                if prediction == "Attack":
                    attack_count += 1
                else:
                    normal_count += 1

                # Actual label is only for evaluating the test dataset
                actual = int(test_data.iloc[index]["label"])

                actual_label = (
                    "Attack" if actual == 1 else "Normal"
                )

                print(f"\nRecord {index + 1}")
                print("Actual Traffic:", actual_label)
                print("Predicted Traffic:", prediction)
                print("Attack Probability:", probability, "%")

            

            print("\n========== FINAL SUMMARY ==========")

            print("Model Used:", selected_model)
            print("Records Tested:", number_of_records)
            print("Normal Predictions:", normal_count)
            print("Attack Predictions:", attack_count)

            print("\nClient testing completed!")

except ConnectionRefusedError:
    print("\nERROR: Could not connect to IDS server.")
    print("Please start ids_server.py in Terminal 1.")

except (OSError, json.JSONDecodeError) as error:
    print("\nCommunication error:", error)
