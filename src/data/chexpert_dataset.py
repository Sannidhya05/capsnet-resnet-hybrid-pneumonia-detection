import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import os
from .transforms import get_transforms


class CheXpertPneumoniaDataset(Dataset):

    def __init__(self,
                 csv_path,
                 image_root,
                 split="train",
                 use_clahe=False):

        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)

        self.image_root = image_root
        self.transform = get_transforms(use_clahe)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_path = os.path.join(self.image_root, row["Path"])
        label = float(row["Pneumonia"])

        image = Image.open(image_path).convert("L")

        image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)
