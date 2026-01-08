import flwr as fl
import matplotlib.pyplot as plt
import numpy as np
import ray
import pandas as pd
from typing import Dict
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
import time
import hashlib
import json

from src.data_processing import load_and_preprocess_data, select_features, partition_data
from src.model import create_model
from src.client import HonestFlowerClient, MaliciousFlowerClient
from src.blockchain_sim import init_blockchain_ledgers, SimpleBlockchain
from src.explainability import run_shap_analysis
from src.zk_proof import run_zk_proof_workflow

from src.strategy import SaveModelStrategy

# --- Constants ---
# To make it run faster for demo purposes, you might want to lower these
NUM_CLIENTS = 20
NUM_ROUNDS = 5 # Reduced from 50/100 for quicker testing/running
DATASET_NAME = 'heart_disease'
NUM_MALICIOUS_CLIENTS = 4

def get_evaluate_fn_full_metrics(test_data, input_shape):
    x_test, y_test = test_data
    def evaluate(server_round: int, parameters: fl.common.NDArrays, config: dict):
        model = create_model(input_shape)
        model.set_weights(parameters)
        loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
        y_pred = (model.predict(x_test, verbose=0) > 0.5).astype("int32")
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        print(f"Round {server_round}: Accuracy={accuracy:.4f}, F1={f1:.4f}")
        return loss, {"accuracy": accuracy, "precision": precision, "recall": recall, "f1_score": f1}
    return evaluate

def fit_config(server_round: int):
    return {"server_round": server_round}

def main():
    if ray.is_initialized():
        ray.shutdown()

    # --- Step 0: Initialize Blockchain ---
    df_model_registry, df_inference_log, df_feedback_log = init_blockchain_ledgers()
    blockchain = SimpleBlockchain()

    # --- Step 1: Load Data ---
    print(f"Loading data for {DATASET_NAME}...")
    try:
        X, y = load_and_preprocess_data(dataset_name=DATASET_NAME, data_dir='data')
    except FileNotFoundError as e:
        print(e)
        return

    num_features = 10 if DATASET_NAME == 'heart_disease' else 15
    X_selected = select_features(X, y, num_features=num_features)
    input_shape = X_selected.shape[1]

    X_train_main, X_test_server, y_train_main, y_test_server = train_test_split(
        X_selected, y, test_size=0.2, random_state=42
    )

    # --- Step 2: Partition Data ---
    client_partitions = partition_data(X_train_main, y_train_main, NUM_CLIENTS)

    # --- Step 3: Define Client Function ---
    malicious_client_ids = [str(i) for i in range(NUM_MALICIOUS_CLIENTS)]
    
    def client_fn(cid: str) -> fl.client.Client:
        (train_data, test_data) = client_partitions[int(cid)]
        model = create_model(input_shape)
        
        if cid in malicious_client_ids:
            # Malicious client
            client = MaliciousFlowerClient(cid, model, train_data, test_data, blockchain, corruption_fraction=0.8)
        else:
            # Honest client
            client = HonestFlowerClient(cid, model, train_data, test_data, blockchain)
            
        return client.to_client()

    # --- Step 4: Define Strategy ---
    strategy = SaveModelStrategy(
        fraction_fit=0.2,
        fraction_evaluate=0.2,
        min_fit_clients=4,
        min_evaluate_clients=4,
        min_available_clients=NUM_CLIENTS,
        evaluate_fn=get_evaluate_fn_full_metrics((X_test_server, y_test_server), input_shape),
        on_fit_config_fn=fit_config,
    )

    # --- Step 5: Start Simulation ---
    print("Starting simulation...")
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )

    print("\n--- Federated Training Complete ---")

    # --- Step 6: Log Final Model ---
    final_parameters = strategy.aggregated_parameters
    if final_parameters:
        final_weights = fl.common.parameters_to_ndarrays(final_parameters)
        model_weights_str = str([w.tolist() for w in final_weights])
        model_hash = hashlib.sha256(model_weights_str.encode()).hexdigest()
        ipfs_model_hash = f"ipfs://{model_hash}"
        
        new_model_entry = {
            "version_id": 1,
            "federated_round": NUM_ROUNDS,
            "model_weights_hash_ipfs": ipfs_model_hash,
            "timestamp": time.time()
        }
        df_model_registry = pd.concat([df_model_registry, pd.DataFrame([new_model_entry])], ignore_index=True)
        print("Final model logged to Model Registry.")
        print(df_model_registry.head())
        
        # --- Step 7: SHAP Analysis ---
        final_model, df_inference_log = run_shap_analysis(
            final_weights, 
            input_shape, 
            X_train_main[np.random.choice(X_train_main.shape[0], 100, replace=False)], 
            X_test_server, 
            df_inference_log
        )
        
        # --- Step 8: ZK Proof Generation ---
        zk_metrics, df_inference_log = run_zk_proof_workflow(
            final_model, 
            X_test_server, 
            df_inference_log
        )
        
        if zk_metrics:
            # Save ZK metrics plot
            zkp_metrics_plot = {
                'One-Time Setup': zk_metrics['setup_time'],
                'Proof Generation': zk_metrics['proof_time'],
                'Proof Verification': zk_metrics['verify_time']
            }
            fig, ax = plt.subplots(figsize=(8, 6))
            bars = ax.bar(zkp_metrics_plot.keys(), zkp_metrics_plot.values(), color=['skyblue', 'salmon', 'lightgreen'])
            ax.set_ylabel('Time (seconds)')
            ax.set_title('ZK-Proof Performance Overhead', fontsize=16)
            ax.set_yscale('log')
            ax.bar_label(bars, fmt='%.4f')
            plt.savefig("zkp_overhead_chart.png")
            print("Saved ZK overhead chart.")

    else:
        print("Error: Could not retrieve final model parameters.")

    # --- Step 9: Save Results & Visualize ---
    # Blockchain export
    print("\n--- Final Blockchain State (last 5 blocks) ---")
    for block in blockchain.chain[-5:]:
        print(json.dumps(block, indent=2, sort_keys=True))

    rounds, accuracy = zip(*history.metrics_centralized['accuracy'])
    if 'f1_score' in history.metrics_centralized:
        _, f1 = zip(*history.metrics_centralized['f1_score'])
        plt.figure(figsize=(10, 5))
        plt.plot(rounds, accuracy, label='Global Accuracy')
        plt.plot(rounds, f1, label='Global F1-Score', linestyle='--')
        plt.legend()
    else:
        plt.plot(rounds, accuracy)
        
    plt.title('Model Performance')
    plt.xlabel('Round')
    plt.ylabel('Score')
    plt.grid(True)
    plt.savefig('simulation_results.png')
    print("Results saved to simulation_results.png")

if __name__ == "__main__":
    main()
