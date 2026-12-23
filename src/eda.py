
import numpy as np
import matplotlib.pyplot as plt

from elpv_dataset.utils import load_dataset

# Wczytanie danych
images, probabilities, cell_types = load_dataset()

print("Liczba obrazów:", len(images))
print("Rozmiar obrazów:", images.shape)

# Rozkład prawdopodobieństw defektu
values, counts = np.unique(probabilities, return_counts=True)

plt.figure(figsize=(8, 5))
plt.bar([str(v) for v in values], counts)
plt.title("Rozkład prawdopodobieństwa defektu")
plt.xlabel("Prawdopodobieństwo")
plt.ylabel("Liczba obrazów")
plt.tight_layout()
plt.savefig("results/figures/defect_distribution.png")
plt.show()

# Rozkład typów ogniw
types, type_counts = np.unique(cell_types, return_counts=True)

plt.figure(figsize=(7, 5))
plt.bar(types, type_counts)
plt.title("Rozkład typów ogniw")
plt.xlabel("Typ ogniwa")
plt.ylabel("Liczba obrazów")
plt.tight_layout()
plt.savefig("results/figures/cell_types.png")
plt.show()

# Przykładowe obrazy
fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for i, value in enumerate(values):
    index = np.where(probabilities == value)[0][0]
    axes[0, i].imshow(images[index], cmap="gray")
    axes[0, i].set_title(f"Defect: {value}")
    axes[0, i].axis("off")

    axes[1, i].text(
        0.5, 0.5,
        f"Type: {cell_types[index]}",
        ha="center",
        va="center"
    )
    axes[1, i].axis("off")

plt.tight_layout()
plt.savefig("results/figures/sample_images.png")
plt.show()

print("EDA zakończone. Wykresy zapisano w results/figures/")
