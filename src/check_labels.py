
import pandas as pd
from pathlib import Path
import elpv_dataset

package_dir = Path(elpv_dataset.__file__).parent
csv_path = package_dir / "data" / "labels.csv"

df = pd.read_csv(
    csv_path,
    sep=r"\s+",
    header=None,
    names=["image", "probability", "cell_type"]
)

print("\n--- PIERWSZE REKORDY ---")
print(df.head(10).to_string(index=False))

print("\n--- INFORMACJE ---")
print(df.info())

print("\n--- LICZBA OBRAZÓW ---")
print(len(df))

print("\n--- ROZKŁAD ETYKIET ---")
print(df["probability"].value_counts().sort_index())

print("\n--- ROZKŁAD TYPÓW OGNIW ---")
print(df["cell_type"].value_counts())

print("\n--- BRAKUJĄCE WARTOŚCI ---")
print(df.isnull().sum())

print("\n--- UNIKALNE TYPY OGNIW ---")
print(df["cell_type"].unique())
