import flwr as fl
import tensorflow as tf

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, model, train_data, test_data):
        self.cid = cid
        self.model = model
        self.x_train, self.y_train = train_data
        self.x_test, self.y_test = test_data

    def get_parameters(self, config):
        """Return model parameters as a list of NumPy ndarrays."""
        print(f"[Client {self.cid}] get_parameters")
        return self.model.get_weights()

    def set_parameters(self, parameters):
        """Update local model parameters."""
        self.model.set_weights(parameters)

    def fit(self, parameters, config):
        """
        Train the model on local data.
        
        Args:
            parameters (List[np.ndarray]): The current global model parameters.
            config (dict): A dictionary of configuration instructions from the server.
        """
        print(f"\n[Client {self.cid}] fit, config: {config}")
        self.set_parameters(parameters)
        
        # Train the model
        # The paper specifies 5 local epochs per round
        self.model.fit(
            self.x_train,
            self.y_train,
            epochs=5,  # As per paper's Table 1
            batch_size=32, # As per paper's Table 1
            verbose=0
        )
        
        # Return the updated parameters and the number of training examples
        return self.model.get_weights(), len(self.x_train), {}

    def evaluate(self, parameters, config):
        """
        Evaluate the model on local test data.
        
        Args:
            parameters (List[np.ndarray]): The current global model parameters.
            config (dict): A dictionary of configuration instructions from the server.
        """
        print(f"[Client {self.cid}] evaluate, config: {config}")
        self.set_parameters(parameters)
        
        # Evaluate the model
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)
        
        # Return the loss, number of test examples, and the accuracy metric
        return float(loss), len(self.x_test), {"accuracy": float(accuracy)}
