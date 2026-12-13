
"""
Лабораторная работа №4.
Визуализация датасета CIFAR-10 и аугментации.
"""

import random

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    SEED,
    RESULTS_DIR,
    CLASS_NAMES,
    NUM_CLASSES,
    FIGURE_DPI,
    SAMPLE_IMAGES_COUNT,
    AUGMENTATION_EXAMPLES,
    create_directories,
)

from src.utils import set_seed

from src.data_loader import (
    load_raw_datasets,
    make_split_indices,
    count_classes,
)

from src.augmentation import (
    get_visualization_transforms,
)


# ============================================================
# 1. Настройка оформления графиков
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


COLORS = {
    "train": "#2563EB",
    "validation": "#14B8A6",
    "test": "#F59E0B",
    "baseline": "#2563EB",
    "augmented": "#16A34A",
}


# ============================================================
# 2. Сохранение графиков
# ============================================================

def save_figure(fig, filename):
    """Сохранение графического материала."""

    create_directories()

    path = RESULTS_DIR / filename

    fig.savefig(
        path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {path}")

    return path


# ============================================================
# 3. Выбор изображений из каждого класса
# ============================================================

def select_balanced_samples(
    dataset,
    samples_per_class=2,
    seed=SEED,
):
    """Выбор одинакового количества изображений каждого класса."""

    targets = np.asarray(dataset.targets)

    generator = random.Random(seed)

    selected_indices = []

    for class_index in range(NUM_CLASSES):

        class_indices = np.flatnonzero(
            targets == class_index
        ).tolist()

        selected_indices.extend(
            generator.sample(
                class_indices,
                samples_per_class,
            )
        )

    return selected_indices


# ============================================================
# 4. Визуализация оригинальных изображений
# ============================================================

def plot_dataset_samples(dataset):

    samples_per_class = (
        SAMPLE_IMAGES_COUNT // NUM_CLASSES
    )

    selected_indices = select_balanced_samples(
        dataset,
        samples_per_class=samples_per_class,
    )

    fig, axes = plt.subplots(
        samples_per_class,
        NUM_CLASSES,
        figsize=(17, 4.5),
        squeeze=False,
    )

    fig.suptitle(
        "CIFAR-10: Original Dataset Samples",
        fontsize=19,
        fontweight="bold",
    )

    for class_index in range(NUM_CLASSES):

        for sample_index in range(samples_per_class):

            position = (
                class_index * samples_per_class
                + sample_index
            )

            image_index = selected_indices[position]

            image, label = dataset[image_index]

            ax = axes[sample_index, class_index]

            ax.imshow(
                image,
                interpolation="nearest",
            )

            if sample_index == 0:
                ax.set_title(
                    CLASS_NAMES[label],
                    fontsize=11,
                )

            ax.axis("off")

    fig.tight_layout(
        rect=(0, 0, 1, 0.90)
    )

    return save_figure(
        fig,
        "dataset_samples.png",
    )


# ============================================================
# 5. Визуализация аугментации
# ============================================================

def plot_augmentation_examples(dataset):

    set_seed()

    transformations = get_visualization_transforms()

    transformation_names = list(
        transformations.keys()
    )

    # Выбираем изображения различных классов.

    selected_indices = select_balanced_samples(
        dataset,
        samples_per_class=1,
    )

    generator = random.Random(SEED)

    selected_indices = generator.sample(
        selected_indices,
        AUGMENTATION_EXAMPLES,
    )

    rows = len(selected_indices)
    columns = len(transformation_names)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(12, rows * 2.3),
        squeeze=False,
    )

    fig.suptitle(
        "CIFAR-10: Image Augmentation Comparison",
        fontsize=19,
        fontweight="bold",
    )

    for row_index, image_index in enumerate(
        selected_indices
    ):

        image, label = dataset[image_index]

        for column_index, name in enumerate(
            transformation_names
        ):

            transform = transformations[name]

            transformed = transform(image)

            displayed_image = (
                transformed
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

            ax = axes[row_index, column_index]

            ax.imshow(
                displayed_image,
                interpolation="nearest",
            )

            ax.axis("off")

            if row_index == 0:

                ax.set_title(
                    name,
                    fontweight="bold",
                    fontsize=12,
                )

            if column_index == 0:

                ax.text(
                    -0.10,
                    0.5,
                    CLASS_NAMES[label],
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=11,
                    fontweight="bold",
                )

    fig.tight_layout(
        rect=(0.03, 0, 1, 0.94)
    )

    return save_figure(
        fig,
        "augmentation_examples.png",
    )


# ============================================================
# 6. Распределение изображений по классам
# ============================================================

def plot_class_distribution(
    train_dataset,
    test_dataset,
    train_indices,
    val_indices,
):

    targets = np.asarray(
        train_dataset.targets
    )

    train_counts = count_classes(
        targets[train_indices]
    )

    val_counts = count_classes(
        targets[val_indices]
    )

    test_counts = count_classes(
        test_dataset.targets
    )

    positions = np.arange(NUM_CLASSES)

    bar_width = 0.25

    fig, ax = plt.subplots(
        figsize=(14, 6),
    )

    ax.bar(
        positions - bar_width,
        train_counts,
        width=bar_width,
        color=COLORS["train"],
        label="Training",
    )

    ax.bar(
        positions,
        val_counts,
        width=bar_width,
        color=COLORS["validation"],
        label="Validation",
    )

    ax.bar(
        positions + bar_width,
        test_counts,
        width=bar_width,
        color=COLORS["test"],
        label="Test",
    )

    ax.set_title(
        "CIFAR-10: Class Distribution",
        fontsize=18,
        fontweight="bold",
        pad=20,
    )

    ax.set_xlabel("Image class")
    ax.set_ylabel("Number of images")

    ax.set_xticks(positions)

    ax.set_xticklabels(
        CLASS_NAMES,
        rotation=25,
        ha="right",
    )

    ax.set_ylim(
        0,
        max(train_counts) * 1.15,
    )

    ax.legend(
        loc="upper right",
        frameon=False,
    )

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    return save_figure(
        fig,
        "class_distribution.png",
    )


# ============================================================
# 7. Проверка сохранённых файлов
# ============================================================

def validate_visualizations(paths):

    print()
    print("-" * 65)
    print("VISUALIZATION FILES VALIDATION")
    print("-" * 65)

    total_size = 0

    for path in paths:

        assert path.exists()
        assert path.is_file()
        assert path.stat().st_size > 0

        size = path.stat().st_size

        total_size += size

        print(
            f"{path.name}: "
            f"{size / 1024:.2f} KB - OK"
        )

    print("-" * 65)

    print(f"Generated figures: {len(paths)}")

    print(
        f"Total size: "
        f"{total_size / 1024:.2f} KB"
    )

    print("ALL VISUALIZATION FILES VERIFIED")


# ============================================================
# 8. Основная функция
# ============================================================

def main():

    set_seed()
    create_directories()

    print("=" * 65)
    print("CIFAR-10 DATASET VISUALIZATION")
    print("=" * 65)

    print("Loading local CIFAR-10 dataset...")

    train_dataset, test_dataset = (
        load_raw_datasets(download=False)
    )

    train_indices, val_indices = (
        make_split_indices(
            train_dataset.targets
        )
    )

    print()
    print("[1/3] Generating original image samples...")

    samples_path = plot_dataset_samples(
        train_dataset
    )

    print()
    print("[2/3] Generating augmentation examples...")

    augmentation_path = (
        plot_augmentation_examples(
            train_dataset
        )
    )

    print()
    print("[3/3] Generating class distribution...")

    distribution_path = plot_class_distribution(
        train_dataset,
        test_dataset,
        train_indices,
        val_indices,
    )

    validate_visualizations([
        samples_path,
        augmentation_path,
        distribution_path,
    ])

    print("=" * 65)
    print("VISUALIZATION COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
