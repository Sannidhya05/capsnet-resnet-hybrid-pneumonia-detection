import os
import torch
from models import get_resnet18, CapsNet, ResCapsNet

def test_models():
    print("=== STARTING MODEL LOAD AND FORWARD PASS TEST ===")
    
    # Paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
    device = torch.device("cpu")
    
    # Dummy input
    dummy_input = torch.zeros(1, 1, 224, 224)
    print(f"Created dummy grayscale tensor of shape: {dummy_input.shape}")
    
    # 1. ResNet18 (Tensor Augmented)
    print("\n--- Testing ResNet-18 (Augmented) ---")
    model_resnet = get_resnet18()
    resnet_path = os.path.join(WEIGHTS_DIR, "resnet18_tensor_augmented", "best_model.pth")
    if os.path.exists(resnet_path):
        model_resnet.load_state_dict(torch.load(resnet_path, map_location=device))
        print("Successfully loaded ResNet18 baseline state dict.")
    else:
        print(f"Skipping checkpoint load (file not found at {resnet_path}). testing structure only.")
    
    model_resnet.eval()
    with torch.no_grad():
        output = model_resnet(dummy_input)
        prob = torch.sigmoid(output).item()
        print(f"ResNet-18 forward pass successful. Output: {output.item():.4f}, Sigmoid: {prob:.4f}")
        
    # 2. CapsNet (Baseline)
    print("\n--- Testing CapsNet (Baseline) ---")
    model_caps = CapsNet()
    caps_path = os.path.join(WEIGHTS_DIR, "capsnet_baseline", "best_model.pth")
    if os.path.exists(caps_path):
        model_caps.load_state_dict(torch.load(caps_path, map_location=device))
        print("Successfully loaded CapsNet baseline state dict.")
    else:
        print(f"Skipping checkpoint load (file not found at {caps_path}). testing structure only.")
        
    model_caps.eval()
    with torch.no_grad():
        output = model_caps(dummy_input)
        print(f"CapsNet forward pass successful. Output capsule length: {output.item():.4f}")
        
    # 3. ResCapsNet (CLAHE)
    print("\n--- Testing ResCapsNet (CLAHE) ---")
    model_hybrid = ResCapsNet()
    hybrid_path = os.path.join(WEIGHTS_DIR, "rescapsnet_clahe", "best_model.pth")
    if os.path.exists(hybrid_path):
        model_hybrid.load_state_dict(torch.load(hybrid_path, map_location=device))
        print("Successfully loaded ResCapsNet state dict.")
    else:
        print(f"Skipping checkpoint load (file not found at {hybrid_path}). testing structure only.")
        
    model_hybrid.eval()
    with torch.no_grad():
        output = model_hybrid(dummy_input)
        print(f"ResCapsNet forward pass successful. Output capsule length: {output.item():.4f}")
        
    print("\n=== ALL TESTS COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    test_models()
