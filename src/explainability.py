import flwr as fl
import tensorflow as tf
import numpy as np
import shap
import matplotlib.pyplot as plt
import os
import hashlib
from time import time
import pandas as pd
from src.model import create_model

def run_shap_analysis(final_model_weights, input_shape, X_train_sample, X_test, df_inference_log, output_dir="."):
    """
    Runs SHAP analysis on the final global model.
    """
    print("\n--- Generating XAI Explanations with SHAP ---")
    
    # Reconstruct the model
    final_global_model = create_model(input_shape)
    final_global_model.set_weights(final_model_weights)
    print("Final global model loaded with aggregated weights.")
    
    # Create explainer
    # Using a sample of background data (e.g., 100 samples)
    background_data = X_train_sample
    explainer = shap.KernelExplainer(final_global_model.predict, background_data)
    
    print("Calculating SHAP values... (this may take a moment)")
    # We'll use the whole test set for summary, or a subset if it's too large
    shap_values = explainer.shap_values(X_test)
    
    # Generate summary plot
    print("Generating SHAP summary plot...")
    plt.figure()
    shap.summary_plot(shap_values[0], X_test, feature_names=[f'feature_{i}' for i in range(X_test.shape[1])], show=False)
    summary_plot_path = os.path.join(output_dir, "shap_summary_plot.png")
    plt.savefig(summary_plot_path, bbox_inches='tight')
    plt.close()
    
    # Generate per-instance explanations for the first few test samples
    inference_counter = 0
    updated_inference_log = []
    
    for i in range(len(X_test)):
        inference_counter += 1
        instance = X_test[i:i+1]
        
        # 1. Get prediction
        prediction_prob = final_global_model.predict(instance, verbose=0)[0][0]
        prediction_output = f"{{'class': 1, 'prob': {prediction_prob:.4f}}}" if prediction_prob > 0.5 else f"{{'class': 0, 'prob': {prediction_prob:.4f}}}"
        
        # 2. Generate hashes
        input_hash = hashlib.sha256(str(instance).encode()).hexdigest()
        ipfs_explanation_hash = "N/A"
        
        # 3. Generate summary/force plot for the first 5 examples
        if i < 5:
            shap_values_instance = explainer.shap_values(instance)
            plot_filename = os.path.join(output_dir, f"shap_inference_{inference_counter}.png")
            
            plt.figure()
            shap.force_plot(
                explainer.expected_value[0], 
                shap_values_instance[0][0], 
                instance[0], 
                feature_names=[f'feature_{j}' for j in range(X_test.shape[1])], 
                matplotlib=True, 
                show=False
            )
            plt.savefig(plot_filename, bbox_inches='tight')
            plt.close()
            
            # Simulate uploading to IPFS
            ipfs_explanation_hash = f"ipfs://{hashlib.sha256(plot_filename.encode()).hexdigest()}"
            
        # 4. Create log entry
        new_inference_entry = {
            "inference_id": inference_counter,
            "model_version_used": 1, 
            "input_data_hash": input_hash,
            "prediction_output": prediction_output,
            "explanation_hash_ipfs": ipfs_explanation_hash,
            "zk_proof_hash": "N/A", # Will be filled by ZK module
            "timestamp": time()
        }
        updated_inference_log.append(new_inference_entry)
        
    print(f"--- {len(X_test)} inferences generated and logged ---")
    
    # Update the dataframe
    new_inferences_df = pd.DataFrame(updated_inference_log)
    df_inference_log = pd.concat([df_inference_log, new_inferences_df], ignore_index=True)
    
    return final_global_model, df_inference_log
