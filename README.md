# Comparative Chest X-Ray Pneumonia Analysis & Interactive Diagnostic Dashboard

An academic research and interactive software implementation for pneumonia detection from Chest X-Ray (CXR) scans. This repository evaluates three distinct deep learning architectures—**ResNet-18 (Augmented)**, **Capsule Networks (CapsNet)**, and a hybrid **ResCapsNet (CLAHE)** model—preprocessed with Contrast Limited Adaptive Histogram Equalization (CLAHE). It also features an interactive, real-time diagnostic dashboard to upload scans, preprocess images, tune thresholds, and compare models in parallel.

---

## 📊 Model Performance & Comparative Results

Based on testing evaluations conducted on the CheXpert dataset splits (1,593 test scans: 1,203 Normal, 390 Pneumonia), the models achieved the following performance metrics:

| Model Architecture | Input Preprocessing | Area Under ROC (AUC) | Sensitivity (Recall) | Specificity | Calibrated Threshold |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ResCapsNet (Hybrid)** | Grayscale + CLAHE | **0.7244** | 65.13% | **67.50%** | `0.4314` |
| **ResNet-18 (CNN)** | Grayscale + Augmentations | 0.7136 | 62.56% | 66.25% | `0.1302` |
| **CapsNet (Baseline)** | Standard Grayscale | 0.6790 | **71.79%** | 55.61% | `0.4256` |

### Key Insights:
1. **ResCapsNet (CLAHE)** combines the spatial invariant feature extraction of ResNet-18 with the routing agreement capabilities of Capsule Networks, yielding the highest overall classification capability (**0.7244 AUC**).
2. **CapsNet** demonstrates the highest sensitivity (**71.79%**), making it highly effective at catching positive cases of Pneumonia, though it exhibits a higher false-positive rate.
3. Preprocessing using **CLAHE** significantly enhances contrast within the thoracic lung borders, highlighting the opacities and consolidations that represent pneumonia.

---

## 📁 Repository Structure

```files
├── notebooks/                  # Jupyter notebooks for data engineering and training
│   ├── 01_clean_dataset.ipynb  # Dataset cleanup and verification
│   ├── 03_dataset_exploration.ipynb
│   ├── 06_resnet18_baseline_training.ipynb
│   ├── 10_capsnet_baseline_training.ipynb
│   ├── 13_rescapsnet_clahe_training.ipynb
│   └── 14_Results.ipynb        # Final model testing and ROC AUC computations
├── weights/                    # Saved PyTorch checkpoing weights (.pth)
│   ├── resnet18_tensor_augmented/
│   ├── capsnet_baseline/
│   └── rescapsnet_clahe/
├── app/                        # Interactive Full-Stack Dashboard
│   ├── backend/                # FastAPI Python Server
│   │   ├── models.py           # PyTorch network class definitions
│   │   ├── server.py           # API endpoints & preprocessing routes
│   │   └── test_inference.py   # Local CPU forward-pass verification script
│   ├── frontend/               # Vite-React UI client
│   │   ├── src/App.jsx         # React UI controller
│   │   └── src/index.css       # Premium Dark-mode glassmorphic styles
│   └── samples/                # Mock X-Rays for immediate local testing
└── README.md
```

---

## 🚀 Running the Dashboard Locally

### 1. Prerequisites
Ensure you have Python 3.8+ and Node.js installed.

### 2. Backend Setup
1. Open a terminal and navigate to the backend directory:
   ```bash
   cd app/backend
   ```
2. Install Python packages:
   ```bash
   pip install torch torchvision opencv-python fastapi uvicorn python-multipart pydantic
   ```
3. Run the local CPU verification script to verify weights load properly:
   ```bash
   python test_inference.py
   ```
4. Start the FastAPI server:
   ```bash
   python server.py
   ```
   *The backend will be running at `http://localhost:8000`.*

### 3. Frontend Setup
1. Open a second terminal and navigate to the frontend directory:
   ```bash
   cd app/frontend
   ```
2. Install Node packages:
   ```bash
   npm install
   ```
3. Launch the development server:
   ```bash
   npm run dev
   ```
   *The React interface will be running at `http://localhost:5173`.*

---

## 🛠️ Interface Functionality

- **Drag-and-Drop Uploader**: Upload any chest X-ray file (PNG, JPG) for evaluation.
- **Preprocessing Visual Comparison**: Displays the original uploaded scan, standard grayscaling, and CLAHE enhanced scan side-by-side.
- **Inference Metrics & Gauges**: Evaluates the image against all three models in parallel and displays confidence levels.
- **Dynamic Threshold Tuning**: Includes slider handles to dynamically adjust the classification threshold for each model in real-time, instantly updating the Normal vs Pneumonia output badges.
- **Quick Test Samples**: Package includes pre-generated standard normal and pneumonia X-ray scans. Click the test buttons in the uploader card to execute a diagnostic run instantly.
