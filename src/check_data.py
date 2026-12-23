import numpy as np
from elpv_dataset.utils import load_dataset

print("Wczytywanie zbioru ELPV...")

images, probabilities, cell_types = load_dataset()

print("\n--- INFORMACJE O ZBIORZE ---")
print("Liczba obrazów:", len(images))
print("Kształt danych:", images.shape)
print("Typ danych:", images.dtype)

print("\n--- ETYKIETY ---")
print("Prawdopodobieństwa i liczności:")
print(np.unique(probabilities, return_counts=True))

print("\nTypy ogniw i liczności:")
print(np.unique(cell_types, return_counts=True))

print("\n--- KONTROLA ---")
print("Minimalna wartość:", images.min())
print("Maksymalna wartość:", images.max())
print("Brakujące wartości:", np.isnan(images).sum())

print("\nWczytanie zakończone!")