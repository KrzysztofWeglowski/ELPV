"""Trening trzech strategii transfer learning + baseline bez DL.

Loguje co epochie do results/experiments_log.csv i zapisuje krzywe uczenia.
Uzycie: python -m src.train --strategy frozen|layer4|scratch
"""
import argparse
import json
import time

import torch as _t
_t.set_num_threads(12)
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader

from src.config import (BATCH_SIZE, CHECKPOINT_DIR, DEVICE, EPOCHS,
                        LEARNING_RATE, RESULTS_DIR, SEED, DATA_DIR)
from src.dataset import ELPVDataset
from src.model import create_model, configure_strategy

LOG_PATH = RESULTS_DIR / "experiments_log.csv"


def log_run(row: dict):
    header = not LOG_PATH.exists()
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        if header:
            f.write(",".join(row.keys()) + "\n")
        f.write(",".join(str(row[k]) for k in row) + "\n")


def evaluate(model, loader, criterion):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    probs, labels = [], []
    with torch.no_grad():
        for images, y in loader:
            out = model(images.to(DEVICE))
            loss = criterion(out, y.to(DEVICE))
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1).cpu() == y).sum().item()
            total += y.size(0)
            probs.append(torch.softmax(out, dim=1).cpu().numpy())
            labels.append(y.numpy())
    probs = np.concatenate(probs)
    labels = np.concatenate(labels)
    return (loss_sum / total, correct / total,
            f1_score(labels, probs.argmax(1), average="macro"),
            probs, labels)


def train_strategy(strategy: str):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_ds = ELPVDataset(DATA_DIR / "train.csv", train=True)
    val_ds = ELPVDataset(DATA_DIR / "val.csv", train=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = create_model(pretrained=(strategy != "scratch"))
    model, params = configure_strategy(model, strategy)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)

    history = []
    best_val_loss = float("inf")
    ckpt_path = CHECKPOINT_DIR / f"resnet18_{strategy}.pth"

    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for images, y in train_loader:
            images, y = images.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(images)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * y.size(0)
            tr_correct += (out.argmax(1) == y).sum().item()
            tr_total += y.size(0)
        tr_loss /= tr_total
        tr_acc = tr_correct / tr_total

        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion)
        history.append(dict(strategy=strategy, epoch=epoch + 1,
                            train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=val_loss, val_acc=val_acc, val_f1=val_f1))
        print(f"[{strategy}] epoch {epoch+1}/{EPOCHS} "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}",
              flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), ckpt_path)

    train_time = time.time() - t0

    with open(RESULTS_DIR / f"history_{strategy}.json", "w") as f:
        json.dump(history, f, indent=2)

    # Ewaluacja na teście (test nieuzyty do doboru hiperparametrow)
    test_ds = ELPVDataset(DATA_DIR / "test.csv", train=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    test_loss, test_acc, test_f1, probs, labels = evaluate(model, test_loader, criterion)

    metrics = dict(strategy=strategy, test_loss=test_loss, test_acc=test_acc,
                   test_f1=test_f1, train_time_s=round(train_time, 1),
                   best_val_loss=best_val_loss, checkpoint=str(ckpt_path))
    with open(RESULTS_DIR / f"metrics_{strategy}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    log_run(dict(run_type="train", strategy=strategy, epochs=EPOCHS,
                 lr=LEARNING_RATE, batch=BATCH_SIZE,
                 test_acc=round(test_acc, 4), test_f1=round(test_f1, 4),
                 train_time_s=round(train_time, 1)))

    # Krzywa uczenia
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h["epoch"], h["train_loss"], label="train")
    axes[0].plot(h["epoch"], h["val_loss"], label="val")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend()
    axes[0].set_title(f"Strategia: {strategy}")
    axes[1].plot(h["epoch"], h["train_acc"], label="train acc")
    axes[1].plot(h["epoch"], h["val_acc"], label="val acc")
    axes[1].plot(h["epoch"], h["val_f1"], label="val macro-F1")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("metryka"); axes[1].legend()
    axes[1].set_title(f"Strategia: {strategy}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"figures" / f"learning_curve_{strategy}.png", dpi=120)
    plt.close(fig)

    return metrics, probs, labels


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", required=True,
                    choices=["frozen", "layer4", "scratch"])
    args = ap.parse_args()
    m, _, _ = train_strategy(args.strategy)
    print(json.dumps(m, indent=2))
