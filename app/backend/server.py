import os
import io
import base64
import torch
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from torchvision import transforms

from models import get_resnet18, CapsNet, ResCapsNet

# Initialize FastAPI app
app = FastAPI(
    title="Chest X-ray Pneumonia Analysis Backend",
    description="Backend API serving ResNet18, CapsNet, and ResCapsNet models for Pneumonia detection.",
    version="1.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Set base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")

# Instantiate and load model weights on CPU
device = torch.device("cpu")

print("Loading models to CPU...")

# 1. ResNet18 baseline/augmented
model_resnet = get_resnet18()
resnet_path = os.path.join(WEIGHTS_DIR, "resnet18_tensor_augmented", "best_model.pth")
if os.path.exists(resnet_path):
    model_resnet.load_state_dict(torch.load(resnet_path, map_location=device))
    print("Loaded ResNet18 weights.")
else:
    print(f"WARNING: ResNet18 weights not found at {resnet_path}")
model_resnet.eval()

# 2. CapsNet baseline
model_caps = CapsNet()
caps_path = os.path.join(WEIGHTS_DIR, "capsnet_baseline", "best_model.pth")
if os.path.exists(caps_path):
    model_caps.load_state_dict(torch.load(caps_path, map_location=device))
    print("Loaded CapsNet weights.")
else:
    print(f"WARNING: CapsNet weights not found at {caps_path}")
model_caps.eval()

# 3. ResCapsNet CLAHE
model_hybrid = ResCapsNet()
hybrid_path = os.path.join(WEIGHTS_DIR, "rescapsnet_clahe", "best_model.pth")
if os.path.exists(hybrid_path):
    model_hybrid.load_state_dict(torch.load(hybrid_path, map_location=device))
    print("Loaded ResCapsNet weights.")
else:
    print(f"WARNING: ResCapsNet weights not found at {hybrid_path}")
model_hybrid.eval()


# Image preprocessing definitions
def apply_clahe(pil_img):
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) preprocessing.
    Matches the CLAHETransform from training configs.
    """
    img_np = np.array(pil_img)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_np)
    return Image.fromarray(img_clahe)


# Standard transforms (Resize to 224x224 and convert to PyTorch Tensor)
base_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


def get_base64_jpeg(pil_img):
    """
    Converts a PIL Image into a base64 encoded string representing a JPEG.
    """
    buffered = io.BytesIO()
    # If image is grayscale, save it directly
    pil_img.save(buffered, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buffered.getvalue()).decode("utf-8")


@app.get("/api/models-metadata")
def get_models_metadata():
    """
    Returns performance metrics for each model recorded from the research evaluations.
    """
    return {
        "resnet18": {
            "name": "ResNet-18 (Augmented)",
            "description": "Standard CNN architecture (ResNet-18) modified for single-channel input and trained with random horizontal flips and rotations to counter overfitting.",
            "threshold": 0.1302,
            "auc": 0.7136,
            "sensitivity": 0.6256,
            "specificity": 0.6625,
            "confusion_matrix": {"tp": 244, "tn": 797, "fp": 406, "fn": 146}
        },
        "capsnet": {
            "name": "Capsule Network (Baseline)",
            "description": "A standalone Capsule Network baseline consisting of three standard conv layers followed by PrimaryCaps and DigitCaps, utilizing dynamic routing agreement.",
            "threshold": 0.4256,
            "auc": 0.6790,
            "sensitivity": 0.7179,
            "specificity": 0.5561,
            "confusion_matrix": {"tp": 280, "tn": 669, "fp": 534, "fn": 110}
        },
        "rescapsnet": {
            "name": "ResCapsNet (CLAHE)",
            "description": "A hybrid model integrating ResNet-18 as a convolutional feature extractor, feeding into capsule layers. Trained with CLAHE contrast enhancement.",
            "threshold": 0.4314,
            "auc": 0.7244,
            "sensitivity": 0.6513,
            "specificity": 0.6750,
            "confusion_matrix": {"tp": 254, "tn": 812, "fp": 391, "fn": 136}
        }
    }


@app.post("/api/predict")
async def predict_xray(file: UploadFile = File(...)):
    """
    Main prediction endpoint. Takes an uploaded X-ray file, performs preprocessing,
    and returns predictions and processed image visualizations.
    """
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp')):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a chest X-ray image.")
    
    try:
        # Read file contents
        contents = await file.read()
        pil_image = Image.open(io.BytesIO(contents))
        
        # 1. Convert to standardized grayscale
        grayscale_image = pil_image.convert("L")
        
        # 2. Generate CLAHE version
        clahe_image = apply_clahe(grayscale_image)
        
        # 3. Create Base64 strings for frontend visual comparison
        grayscale_b64 = get_base64_jpeg(grayscale_image)
        clahe_b64 = get_base64_jpeg(clahe_image)
        
        # 4. Prepare tensors
        tensor_standard = base_transform(grayscale_image).unsqueeze(0)  # Shape: [1, 1, 224, 224]
        tensor_clahe = base_transform(clahe_image).unsqueeze(0)        # Shape: [1, 1, 224, 224]
        
        # 5. Run inference on CPU
        with torch.no_grad():
            # ResNet18
            resnet_output = model_resnet(tensor_standard)
            resnet_prob = torch.sigmoid(resnet_output).item()
            
            # CapsNet (Baseline)
            caps_output = model_caps(tensor_standard)
            caps_prob = caps_output.item()
            
            # ResCapsNet (CLAHE)
            hybrid_output = model_hybrid(tensor_clahe)
            hybrid_prob = hybrid_output.item()
            
        # Compile response
        return {
            "success": True,
            "predictions": {
                "resnet18": {
                    "confidence": resnet_prob,
                    "default_threshold": 0.1302,
                },
                "capsnet": {
                    "confidence": caps_prob,
                    "default_threshold": 0.4256,
                },
                "rescapsnet": {
                    "confidence": hybrid_prob,
                    "default_threshold": 0.4314,
                }
            },
            "visualizations": {
                "grayscale": grayscale_b64,
                "clahe": clahe_b64
            }
        }
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

# Mount static folder for samples if directory exists
samples_path = os.path.join(BASE_DIR, "app", "samples")
os.makedirs(samples_path, exist_ok=True)
app.mount("/samples", StaticFiles(directory=samples_path), name="samples")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
