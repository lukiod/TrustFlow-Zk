import os
import json
import hashlib
from time import time
import tensorflow as tf
import onnx
import ezkl
import pandas as pd
import numpy as np

def run_zk_proof_workflow(model, X_test, df_inference_log, output_dir="."):
    """
    Runs the EZKL workflow to generate zero-knowledge proofs for model inference.
    """
    print("\n==============================================================================")
    print("Objective 4 & 7: zk-Proof Generation and Overhead Evaluation")
    print("==============================================================================")

    onnx_model_path = os.path.join(output_dir, "network.onnx")
    onnx_fixed_path = os.path.join(output_dir, "network_fixed.onnx")
    saved_model_dir = os.path.join(output_dir, "tmp_model")
    
    # --- 1. Export to SavedModel ---
    tf.saved_model.save(model, saved_model_dir)
    
    # --- 2. Load back to access signatures ---
    loaded_model = tf.saved_model.load(saved_model_dir)
    input_signature = loaded_model.signatures["serving_default"]
    input_tensor_name = list(input_signature.structured_input_signature[1].keys())[0]
    
    num_features = X_test.shape[1]
    input_tensor_full_name = input_tensor_name + ":0"
    input_shape_str = f"[1,{num_features}]"
    
    print(f"Converting to ONNX with input: {input_tensor_full_name} {input_shape_str}")
    
    # --- 3. Convert to ONNX ---
    # We use os.system because !python is jupyter specific
    convert_cmd = (
        f"python -m tf2onnx.convert "
        f"--saved-model {saved_model_dir} "
        f"--output {onnx_model_path} "
        f"--opset 13 "
        f"--inputs \"{input_tensor_full_name}{input_shape_str}\""
    )
    ret = os.system(convert_cmd)
    
    if ret != 0 or not os.path.exists(onnx_model_path):
        raise RuntimeError("ONNX conversion failed.")

    # --- 4. Fix Dynamic Dimensions (from Cell 23) ---
    print("\nFixing dynamic dimensions...")
    model_proto = onnx.load(onnx_model_path)
    for inp in model_proto.graph.input:
        shape = inp.type.tensor_type.shape
        for i, dim in enumerate(shape.dim):
            if dim.dim_param or dim.dim_value == 0:
                if i == 0: # Batch dimension
                    dim.dim_value = 1
                    dim.ClearField('dim_param')
    
    onnx.save(model_proto, onnx_fixed_path)
    print(f"✅ Fixed model saved to {onnx_fixed_path}")
    
    # --- 5. Prepare Input Data for the first inference ---
    # We only generate proof for the first inference to measure overhead
    input_instance = X_test[0:1]
    input_json_path = os.path.join(output_dir, "input.json")
    input_data = {"input_data": input_instance.tolist()}
    
    with open(input_json_path, 'w') as f:
        json.dump(input_data, f)
        
    # --- 6. Run EZKL Workflow ---
    witness_path = os.path.join(output_dir, "witness.json")
    settings_path = os.path.join(output_dir, "settings.json")
    pk_path = os.path.join(output_dir, "test.pk")
    vk_path = os.path.join(output_dir, "test.vk")
    proof_path = os.path.join(output_dir, "test_proof.json")
    compiled_model_path = os.path.join(output_dir, "network.compiled")
    
    metrics = {}
    
    try:
        # Gen settings
        ezkl.gen_settings(onnx_fixed_path, settings_path)
        
        # Calibrate
        ezkl.calibrate_settings(input_json_path, onnx_fixed_path, settings_path, "resources")
        
        # Compile
        t_start = time()
        ezkl.compile_circuit(onnx_fixed_path, compiled_model_path, settings_path)
        metrics['compile_time'] = time() - t_start
        
        # Gen Witness
        ezkl.gen_witness(input_json_path, compiled_model_path, witness_path)
        
        # Setup
        t_start = time()
        ezkl.setup(compiled_model_path, vk_path, pk_path)
        metrics['setup_time'] = time() - t_start
        
        # Prove
        t_start = time()
        ezkl.prove(witness_path, compiled_model_path, pk_path, proof_path)
        metrics['proof_time'] = time() - t_start
        
        # Verify
        t_start = time()
        is_valid = ezkl.verify(proof_path, settings_path, vk_path)
        metrics['verify_time'] = time() - t_start
        
        metrics['proof_size_kb'] = os.path.getsize(proof_path) / 1024
        with open(proof_path, 'rb') as f:
            metrics['proof_hash'] = hashlib.sha256(f.read()).hexdigest()
            
        print("\nZK-PROOF PERFORMANCE METRICS:")
        print(f"Compile Time: {metrics['compile_time']:.4f}s")
        print(f"Setup Time: {metrics['setup_time']:.4f}s")
        print(f"Proof Time: {metrics['proof_time']:.4f}s")
        print(f"Verify Time: {metrics['verify_time']:.4f}s")
        print(f"Proof Size: {metrics['proof_size_kb']:.2f} KB")
        print(f"Valid: {is_valid}")
        
        # Update inference log
        # Assuming inference_id=1 corresponds to this first test
        df_inference_log.loc[df_inference_log['inference_id'] == 1, 'zk_proof_hash'] = metrics['proof_hash']
        
        return metrics, df_inference_log
        
    except Exception as e:
        print(f"EZKL Workflow failed: {e}")
        return None, df_inference_log
