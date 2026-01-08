import flwr as fl
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, List
import pandas as pd # Needed for type hinting if used, though mostly internal
import flwr.common # For typing if needed

from src.data_processing import load_and_preprocess_data, select_features, partition_data
from src.model import create_model
from src.client import FlowerClient
from src.blockchain_sim import init_blockchain_ledgers

# --- Constants ---
NUM_CLIENTS = 20
NUM_ROUNDS = 100
DATASET_NAME = 'heart_disease' # or 'breast_cancer'

def get_evaluate_fn(test_data, input_shape):
    """
    Return an evaluation function for server-side evaluation.
    """
    x_test, y_test = test_data

    def evaluate(server_round: int, parameters: fl.common.NDArrays, config: Dict[str, fl.common.Scalar]):
        model = create_model(input_shape)  # Create a new model instance
        model.set_weights(parameters)  # Set weights to the aggregated global model
        loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
        return loss, {"accuracy": accuracy}

    return evaluate

def main():
    # --- Step 0: Initialize Simulated Blockchain Ledgers ---
    init_blockchain_ledgers()

    # --- Load and select features for the chosen dataset ---
    print(f"Loading data for {DATASET_NAME}...")
    try:
        X, y = load_and_preprocess_data(dataset_name=DATASET_NAME, data_dir='data')
    except FileNotFoundError as e:
        print(e)
        return

    # Select features
    num_features = 10 if DATASET_NAME == 'heart_disease' else 15
    X_selected = select_features(X, y, num_features=num_features)
    
    # Input shape for the model
    input_shape = X_selected.shape[1]

    # --- 1. Create a centralized test set for the server ---
    # We split the data into a training set and a final test set
    X_train_main, X_test_server, y_train_main, y_test_server = train_test_split(
        X_selected, y, test_size=0.1, random_state=42
    )

    # --- 2. Partition the TRAINING data among the clients ---
    client_partitions = partition_data(X_train_main, y_train_main, NUM_CLIENTS)

    print(f"Server test set shape: {X_test_server.shape}")
    
    # Function to create a client for the simulation
    def client_fn(cid: str) -> FlowerClient:
        """Create a Flower client instance."""
        (train_data, test_data) = client_partitions[int(cid)]
        model = create_model(input_shape)
        return FlowerClient(cid, model, train_data, test_data)

    # --- Define the Federated Averaging Strategy ---
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=0.2,
        fraction_evaluate=0.2,
        min_fit_clients=4,
        min_evaluate_clients=4,
        min_available_clients=NUM_CLIENTS,
        evaluate_fn=get_evaluate_fn((X_test_server, y_test_server), input_shape),
    )

    # --- Start the Simulation ---
    print("Starting simulation...")
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )

    print("\n--- Federated Training Complete ---")

    # --- Access the History Object ---
    print("\nGlobal Model Loss History:", history.losses_centralized)
    print("\nGlobal Model Accuracy History:", history.metrics_centralized['accuracy'])

    # Plot the results
    rounds, accuracy = zip(*history.metrics_centralized['accuracy'])
    plt.plot(rounds, accuracy)
    plt.title('Global Model Accuracy over Federated Rounds')
    plt.xlabel('Round')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.savefig('simulation_results.png')
    print("Results saved to simulation_results.png")
    plt.show()

if __name__ == "__main__":
    main()
