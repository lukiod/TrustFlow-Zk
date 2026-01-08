import flwr as fl

class SaveModelStrategy(fl.server.strategy.FedAvg):
    """
    Custom strategy to save the aggregated model parameters after each round.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.aggregated_parameters = None

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters_tuple = super().aggregate_fit(server_round, results, failures)
        
        if aggregated_parameters_tuple is not None:
            self.aggregated_parameters = aggregated_parameters_tuple[0]
            
        return aggregated_parameters_tuple
