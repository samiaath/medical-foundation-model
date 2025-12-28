import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.model_factory import VisualPromptViT

def test_architecture():
    print("Initializing VisualPromptViT...")
    try:
        model = VisualPromptViT(num_prompts=10, num_tasks=3)
        model.eval() # Eval mode mainly for dropout/norm, though we want to check grads for prompts
    except Exception as e:
        print(f"FAILED to initialize model: {e}")
        return

    print("Model initialized successfully.")
    
    # 1. Verify Freezing
    print("\nChecking parameter freezing...")
    frozen_backbone = True
    learnable_prompts = False
    
    for name, param in model.named_parameters():
        if "backbone" in name:
            if param.requires_grad:
                print(f"WARNING: Backbone parameter {name} is NOT frozen.")
                frozen_backbone = False
        elif "prompts" in name or "heads" in name:
            if not param.requires_grad:
                print(f"WARNING: Prompt/Head parameter {name} is frozen.")
            else:
                learnable_prompts = True
                
    if frozen_backbone and learnable_prompts:
        print("PASS: Backbone is frozen and prompts/heads are learnable.")
    else:
        print("FAIL: Parameter freezing/learnable check failed.")

    # 2. Forward Pass
    print("\nRunning Forward Pass...")
    dummy_input = torch.randn(2, 3, 224, 224) # Batch size 2
    task_id = 0 # ChestXray -> 14 classes
    
    try:
        output = model(dummy_input, task_id)
        print(f"Output shape: {output.shape}")
        
        expected_shape = (2, 14)
        if output.shape == expected_shape:
            print("PASS: Output shape matches expected (Batch, Num_Classes).")
        else:
            print(f"FAIL: Expected shape {expected_shape}, got {output.shape}")

    except Exception as e:
        print(f"FAIL: Forward pass error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_architecture()
