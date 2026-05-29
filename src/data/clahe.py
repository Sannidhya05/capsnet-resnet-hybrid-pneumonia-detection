import cv2
import numpy as np
from PIL import Image


class CLAHETransform:
    def __init__(self, clip_limit=2.0, tile_grid_size=(8,8)):
        self.clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=tile_grid_size
        )

    def __call__(self, image):
        # Convert PIL → numpy
        image_np = np.array(image)

        # Apply CLAHE
        image_np = self.clahe.apply(image_np)

        # Convert back to PIL
        return Image.fromarray(image_np)
