import pandas as pd
import hashlib
import json
from time import time

# Represents the ModelRegistry smart contract
df_model_registry = pd.DataFrame(columns=[
    "version_id",
    "federated_round",
    "model_weights_hash_ipfs", # Simulating an IPFS CID for the model weights
    "timestamp"
])

# Represents the InferenceLog smart contract
df_inference_log = pd.DataFrame(columns=[
    "inference_id",
    "model_version_used",
    "input_data_hash",
    "prediction_output",
    "explanation_hash_ipfs", # Simulating an IPFS CID for the explanation image
    "zk_proof_hash",
    "timestamp"
])

# Represents the FeedbackLog smart contract
df_feedback_log = pd.DataFrame(columns=[
    "feedback_id",
    "for_inference_id",
    "clinician_id",
    "is_prediction_correct",
    "feedback_text",
    "timestamp"
])

def init_blockchain_ledgers():
    """
    Initializes Simulated Blockchain Ledgers (DataFrames).
    """
    # Resetting global dataframes if needed for a clean run, 
    # though in this module structure they are initialized at import time.
    print("✅ Initialized Pandas DataFrames as simulated blockchain ledgers.")
    return df_model_registry, df_inference_log, df_feedback_log

class SimpleBlockchain:
    def __init__(self):
        self.chain = []
        # Create the genesis block (the very first block in the chain)
        self.create_block(proof=1, previous_hash='0', data="Genesis Block: Federated Model Initialized")

    def create_block(self, proof, previous_hash, data):
        """
        Creates a new block and adds it to the chain.
        """
        block = {
            'index': len(self.chain) + 1,
            'timestamp': time(),
            'data': data,
            'proof': proof,
            'previous_hash': previous_hash
        }
        self.chain.append(block)
        return block

    def get_previous_block(self):
        """Returns the last block in the chain."""
        return self.chain[-1]

    @staticmethod
    def hash(block):
        """
        Creates a SHA-256 hash of a Block.
        """
        # We must make sure that the Dictionary is Ordered, or we'll have inconsistent hashes
        block_string = json.dumps(block, sort_keys=True).encode()
        return hashlib.sha256(block_string).hexdigest()

print("SimpleBlockchain class defined.")
