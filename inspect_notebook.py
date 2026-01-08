import json
import re

notebook_path = 'notebooks/trusflowzk.ipynb'
output_path = 'notebook_content.txt'

try:
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    with open(output_path, 'w', encoding='utf-8') as out:
        out.write(f"Loaded notebook with {len(nb['cells'])} cells.\n")

        keywords = ['shap', 'onnx', 'ezkl', 'proof', 'verify']
        
        for idx, cell in enumerate(nb['cells']):
            if cell['cell_type'] == 'code':
                source = ''.join(cell['source'])
                if any(k in source.lower() for k in keywords):
                    out.write(f"\n--- Cell {idx} matches keywords ---\n")
                    out.write(source)
                    out.write("\n" + "-" * 30 + "\n")
    print("Done writing to notebook_content.txt")

except Exception as e:
    print(f"Error reading notebook: {e}")
