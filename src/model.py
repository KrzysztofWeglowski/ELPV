import torch.nn as nn
from torchvision import models


def create_model(pretrained=True):
    """ResNet18 z glowica 2-klasowa (ELPV: wada / brak wady)."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def configure_strategy(model, strategy):
    """Ustawia zamrozenie/odmirozenie warstw i zwraca parametry do optymalizacji.

    Strategie (etap 2 pipeline'u):
      frozen  - zamrozone backbone + nowa warstwa fc
      layer4  - fine-tuning ostatniego bloku (layer4) + fc
      scratch - model bez pretrenowania, trenowany od zera (baseline)
    """
    if strategy == "scratch":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        for p in model.parameters():
            p.requires_grad = True
        return model, list(model.parameters())

    if strategy == "frozen":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        return model, list(model.fc.parameters())

    if strategy == "layer4":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.layer4.parameters():
            p.requires_grad = True
        for p in model.fc.parameters():
            p.requires_grad = True
        return model, list(model.layer4.parameters()) + list(model.fc.parameters())

    raise ValueError(f"Nieznana strategia: {strategy}")
