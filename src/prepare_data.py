
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
import elpv_dataset

# Ścieżki
package_dir = Path(elpv_dataset.__file__).parent
labels_path = package_dir / "data" / "labels.csv"

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

# Wczytanie etykiet
df = pd.read_csv(
    labels_path,
    sep=r"\s+",
    header=None,
    names=["image", "probability", "cell_type"]
)

# Klasyfikacja binarna: próg 0.5
df["label"] = (df["probability"] > 0.5).astype(int)

# Stratyfikacja uwzględniająca klasę i typ ogniwa
df["stratum"] = (
    df["label"].astype(str) + "_" + df["cell_type"]
)

# Najpierw wydzielamy test: 15%
train_val, test = train_test_split(
    df,
    test_size=0.15,
    random_state=42,
    stratify=df["stratum"]
)

# Z pozostałych 85% wydzielamy walidację:
# 15% całego zbioru, czyli 15/85 pozostałych danych
train, val = train_test_split(
    train_val,
    test_size=0.15 / 0.85,
    random_state=42,
    stratify=train_val["stratum"]
)

# Usuwamy pomocniczą kolumnę
for name, split in [
    ("train", train),
    ("val", val),
    ("test", test)
]:
    split = split.drop(columns=["stratum"])
    split.to_csv(output_dir / f"{name}.csv", index=False)

    print(f"\n{name.upper()}: {len(split)} obrazów")
    print(split["label"].value_counts().sort_index())

print("\nPodział zakończony!")
print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))
