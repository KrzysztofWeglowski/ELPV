import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from elpv_dataset.utils import load_dataset
from src.config import FIGURES_DIR, RESULTS_DIR


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading ELPV dataset...")

    images, probabilities, cell_types = load_dataset()

    print("\nDATASET INFORMATION")
    print("-------------------")

    print("Number of images:", len(images))
    print("Image shape:", images.shape)
    print("Data type:", images.dtype)

    print("\nDefect probability distribution:")
    unique, counts = np.unique(
        probabilities, return_counts=True
    )

    for value, count in zip(unique, counts):
        print(f"{value:.4f}: {count} images")

    print("\nCell type distribution:")
    unique_types, type_counts = np.unique(
        cell_types, return_counts=True
    )

    for value, count in zip(unique_types, type_counts):
        print(f"{value}: {count} images")

    print("\nImage validation:")
    print("NaN values:", np.isnan(images).sum())
    print("Minimum pixel:", images.min())
    print("Maximum pixel:", images.max())

    # Save annotations
    df = pd.DataFrame({
        "image_id": np.arange(len(images)),
        "defect_probability": probabilities,
        "cell_type": cell_types
    })

    df.to_csv(
        RESULTS_DIR / "dataset_metadata.csv",
        index=False
    )

    # Plot probability distribution
    plt.figure(figsize=(8, 5))

    plt.bar(
        [str(x) for x in unique],
        counts
    )

    plt.title("ELPV defect probability distribution")
    plt.xlabel("Defect probability")
    plt.ylabel("Number of images")

    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "defect_distribution.png"
    )
    plt.close()

    # Plot cell type distribution
    plt.figure(figsize=(7, 5))

    plt.bar(
        unique_types.astype(str),
        type_counts
    )

    plt.title("Solar cell type distribution")
    plt.xlabel("Cell type")
    plt.ylabel("Number of images")

    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "cell_type_distribution.png"
    )
    plt.close()

    # Display example images
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))

    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(
            f"P={probabilities[i]:.2f}, "
            f"{cell_types[i]}"
        )
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "sample_images.png"
    )
    plt.close()

    print("\nEDA files saved successfully!")


if __name__ == "__main__":
    main()