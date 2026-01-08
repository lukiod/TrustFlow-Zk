# TrustFlow ZK - Federated Learning with Simulated Audit Trail

This project implements a Federated Learning simulation using the **Flower** framework and **TensorFlow**. It includes a simulated blockchain-based audit trail (Model Registry, Inference Log, Feedback Log) to demonstrate the concept of trustworthy and auditable federated learning.

## Project Structure

*   `src/`: Contains the source code for the simulation.
    *   `client.py`: Defines the `FlowerClient` class for local model training.
    *   `server.py`: (Logic integrated into main) Server strategy configuration.
    *   `model.py`: Keras model definition.
    *   `data_processing.py`: Data loading, preprocessing, and partitioning.
    *   `blockchain_sim.py`: Simulation of smart contracts/ledgers using Pandas.
*   `data/`: Directory to store the datasets.
*   `main.py`: The entry point to run the simulation.

## Prerequisites

*   Python 3.9+
*   pip

## Installation

1.  Clone the repository:
    ```bash
    git clone <repository_url>
    cd trustflow-task
    ```

2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## dataset Setup

This project supports two datasets: **Heart Disease** and **Breast Cancer**. You need to download them manually and place them in the `data/` directory.

### 1. Heart Disease Dataset
*   **Source**: [Kaggle - Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
*   **Action**: Download `heart.csv` and place it in `data/heart.csv`.

### 2. Breast Cancer Dataset (Optional)
*   **Source**: [Kaggle - Breast Cancer Wisconsin (Diagnostic) Data](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
*   **Action**: Download `data.csv` and place it in `data/data.csv`.

To switch datasets, modify the `DATASET_NAME` constant in `main.py` (default is 'heart_disease').

## Usage

To start the federated learning simulation:

```bash
python main.py
```

This will:
1.  Initialize the simulated blockchain ledgers.
2.  Load and partition the data among 20 clients.
3.  Start a simulation with 100 rounds of Federated Averaging.
4.  Display and save the global model accuracy plot to `simulation_results.png`.

## Simulation Details

*   **Clients**: 20 simulated clients.
*   **Strategy**: FedAvg (Federated Averaging).
*   **Model**: Simple Dense Neural Network.
*   **Privacy/Security**: Includes placeholders for IPFS hashes and ZK proofs (simulated).
