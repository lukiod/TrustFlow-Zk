import flwr as fl
import tensorflow as tf
import numpy as np
from src.blockchain_sim import SimpleBlockchain

class HonestFlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, model, train_data, test_data, blockchain):
        self.cid = cid
        self.model = model
        self.x_train, self.y_train = train_data
        self.x_test, self.y_test = test_data
        self.blockchain = blockchain

    def get_parameters(self, config):
        return self.model.get_weights()

    def set_parameters(self, parameters):
        self.model.set_weights(parameters)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        
        # Train the model
        history = self.model.fit(
            self.x_train, 
            self.y_train, 
            epochs=5, 
            batch_size=32, 
            verbose=0
        )
        local_accuracy = history.history['accuracy'][-1]
        
        # Get server round from config, default to 0 if not present
        current_round = config.get("server_round", 0)
        
        # Blockchain logging
        previous_block = self.blockchain.get_previous_block()
        previous_hash = self.blockchain.hash(previous_block)
        
        update_data = {
            "author_client_id": self.cid,
            "round_number": current_round,
            "num_training_examples": len(self.x_train),
            "local_accuracy": float(local_accuracy)
        }
        
        self.blockchain.create_block(proof=current_round, previous_hash=previous_hash, data=update_data)
        
        return self.model.get_weights(), len(self.x_train), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
        return float(loss), len(self.x_test), {"accuracy": float(accuracy)}


class MaliciousFlowerClient(HonestFlowerClient):
    def __init__(self, cid, model, train_data, test_data, blockchain, corruption_fraction=0.5):
        super().__init__(cid, model, train_data, test_data, blockchain)
        self.corruption_fraction = corruption_fraction
        
        # Make a writable copy of the labels before modifying them (Fix #2 from notebook)
        self.y_train = self.y_train.copy()
        
        num_to_flip = int(len(self.y_train) * self.corruption_fraction)
        if num_to_flip > 0:
            indices_to_flip = np.random.choice(len(self.y_train), size=num_to_flip, replace=False)
            
            print(f"[Client {self.cid} is MALICIOUS] Flipping {num_to_flip} labels.")
            
            # Flip labels (assuming binary 0/1)
            self.y_train[indices_to_flip] = 1 - self.y_train[indices_to_flip]
