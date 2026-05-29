import os
import cv2
import numpy as np

def generate_mock_xrays():
    print("Generating mock chest X-rays for quick testing...")
    
    # Destination directory
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    
    # Size matching models
    height, width = 224, 224
    
    # --- 1. Base Structure function ---
    def get_base_thorax():
        # Grayscale background (body tissue)
        img = np.zeros((height, width), dtype=np.uint8) + 80
        
        # Draw spine (central bright vertical line)
        cv2.line(img, (width//2, 0), (width//2, height), 180, 8)
        # Faint horizontal vertebra lines
        for y in range(10, height, 15):
            cv2.line(img, (width//2 - 10, y), (width//2 + 10, y), 160, 2)
            
        # Draw clavicles (collar bones)
        cv2.line(img, (width//2 - 10, 35), (20, 20), 200, 3)
        cv2.line(img, (width//2 + 10, 35), (width - 20, 20), 200, 3)
        
        # Draw diaphragm (curved bottom muscles)
        cv2.ellipse(img, (width//2 - 50, height - 10), (60, 35), 0, 0, 360, 160, -1)
        cv2.ellipse(img, (width//2 + 50, height - 10), (60, 30), 0, 0, 360, 160, -1)
        
        # Draw lung fields (air is black/very dark)
        # Left lung
        cv2.ellipse(img, (width//2 - 40, height//2), (32, 65), 0, 0, 360, 25, -1)
        # Right lung
        cv2.ellipse(img, (width//2 + 40, height//2), (32, 65), 0, 0, 360, 25, -1)
        
        # Draw mediastinum / heart silhouette (brighter center-left shape)
        cv2.ellipse(img, (width//2 + 10, height//2 + 20), (32, 38), 0, 0, 360, 175, -1)
        
        # Draw ribs (faint, curved white lines overlaying lungs)
        # Left ribs
        for y in range(50, height - 30, 22):
            cv2.ellipse(img, (width//2 - 70, y), (55, 14), 0, 0, 360, 120, 2)
        # Right ribs
        for y in range(50, height - 30, 22):
            cv2.ellipse(img, (width//2 + 70, y), (55, 14), 0, 0, 360, 120, 2)
            
        # Add overall Gaussian blur to make it look like a real soft-tissue X-ray
        img = cv2.GaussianBlur(img, (11, 11), 0)
        
        # Add random high-frequency film grain noise
        noise = np.random.normal(0, 4, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return img
        
    # --- 2. Normal Scan ---
    normal_img = get_base_thorax()
    normal_path = os.path.join(SAMPLES_DIR, "sample_normal.jpg")
    cv2.imwrite(normal_path, normal_img)
    print(f"Saved normal sample scan to {normal_path}")
    
    # --- 3. Pneumonia Scan ---
    pneumonia_img = get_base_thorax()
    # Add dense blurred white patches (opacities / consolidations) inside the right lung field (left side of image)
    mask = np.zeros_like(pneumonia_img)
    cv2.circle(mask, (width//2 - 42, height//2 + 15), 18, 140, -1)
    cv2.circle(mask, (width//2 - 32, height//2 - 10), 12, 100, -1)
    mask = cv2.GaussianBlur(mask, (21, 21), 0)
    
    pneumonia_img = np.clip(pneumonia_img.astype(np.int16) + mask.astype(np.int16), 0, 255).astype(np.uint8)
    
    pneumonia_path = os.path.join(SAMPLES_DIR, "sample_pneumonia.jpg")
    cv2.imwrite(pneumonia_path, pneumonia_img)
    print(f"Saved pneumonia sample scan to {pneumonia_path}")
    print("Mock generation complete.")

if __name__ == "__main__":
    generate_mock_xrays()
