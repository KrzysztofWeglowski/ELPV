from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import elpv_dataset


def eval_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def train_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


class ELPVDataset(Dataset):
    def __init__(self, csv_file, train=False):
        self.data = pd.read_csv(csv_file)
        package_dir = Path(elpv_dataset.__file__).parent
        self.image_dir = package_dir / "data"
        self.transform = train_transform() if train else eval_transform()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = self.image_dir / row["image"]
        image = Image.open(image_path).convert("L")
        label = torch.tensor(row["label"], dtype=torch.long)
        return self.transform(image), label
