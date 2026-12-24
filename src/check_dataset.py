
from torch.utils.data import DataLoader
from src.dataset import ELPVDataset

train_dataset = ELPVDataset(
    "data/processed/train.csv",
    train=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

images, labels = next(iter(train_loader))

print("Kształt obrazów:", images.shape)
print("Kształt etykiet:", labels.shape)
print("Etykiety:", labels)
print("Typ obrazów:", images.dtype)
