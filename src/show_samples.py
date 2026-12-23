import matplotlib.pyplot as plt
from elpv_dataset.utils import load_dataset

images, probabilities, cell_types = load_dataset()

values = [0, 1/3, 2/3, 1]

fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for i, value in enumerate(values):
    index = next(
        j for j, p in enumerate(probabilities)
        if p == value
    )

    axes[0, i].imshow(images[index], cmap="gray")
    axes[0, i].set_title(f"Defect probability: {value}")
    axes[0, i].axis("off")

    axes[1, i].text(
        0.5, 0.5,
        f"Cell type: {cell_types[index]}",
        ha="center",
        va="center"
    )
    axes[1, i].axis("off")

plt.tight_layout()
plt.show()