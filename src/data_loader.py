
"""
Лабораторная работа №4.
Загрузка и разделение датасета CIFAR-10.
"""

import numpy as np

from sklearn.model_selection import train_test_split
from torchvision.datasets import CIFAR10

from src.config import (
    DATA_DIR,
    SEED,
    TRAIN_SIZE,
    VAL_SIZE,
    TEST_SIZE,
    IMAGE_SIZE,
    IMAGE_CHANNELS,
    NUM_CLASSES,
    CLASS_NAMES,
    CLASS_NAMES_RU,
    create_directories,
)


# ============================================================
# 1. Загрузка исходного датасета
# ============================================================

def load_raw_datasets(download=True):
    """Загрузка обучающей и тестовой частей CIFAR-10."""

    create_directories()

    train_dataset = CIFAR10(
        root=str(DATA_DIR),
        train=True,
        download=download,
        transform=None,
    )

    test_dataset = CIFAR10(
        root=str(DATA_DIR),
        train=False,
        download=download,
        transform=None,
    )

    return train_dataset, test_dataset


# ============================================================
# 2. Стратифицированное разделение данных
# ============================================================

def make_split_indices(targets):
    """Получение индексов обучения и валидации."""

    targets = np.asarray(targets)

    indices = np.arange(len(targets))

    train_indices, val_indices = train_test_split(
        indices,
        train_size=TRAIN_SIZE,
        test_size=VAL_SIZE,
        random_state=SEED,
        shuffle=True,
        stratify=targets,
    )

    return train_indices.tolist(), val_indices.tolist()


# ============================================================
# 3. Распределение изображений по классам
# ============================================================

def count_classes(targets):
    """Подсчёт количества изображений каждого класса."""

    return np.bincount(
        np.asarray(targets),
        minlength=NUM_CLASSES,
    )


def print_class_distribution(
    train_dataset,
    test_dataset,
    train_indices,
    val_indices,
):
    """Вывод распределения изображений по классам."""

    targets = np.asarray(train_dataset.targets)

    train_counts = count_classes(targets[train_indices])
    val_counts = count_classes(targets[val_indices])
    test_counts = count_classes(test_dataset.targets)

    print("-" * 65)

    print(
        f"{'Class':<15}"
        f"{'Train':>12}"
        f"{'Validation':>15}"
        f"{'Test':>12}"
    )

    print("-" * 65)

    for index, name in enumerate(CLASS_NAMES):

        print(
            f"{name:<15}"
            f"{train_counts[index]:>12}"
            f"{val_counts[index]:>15}"
            f"{test_counts[index]:>12}"
        )

    print("-" * 65)

    print(
        f"{'TOTAL':<15}"
        f"{train_counts.sum():>12}"
        f"{val_counts.sum():>15}"
        f"{test_counts.sum():>12}"
    )

    print("-" * 65)


# ============================================================
# 4. Проверка корректности датасета
# ============================================================

def validate_datasets(
    train_dataset,
    test_dataset,
    train_indices,
    val_indices,
):
    """Проверка размеров и независимости выборок."""

    assert len(train_dataset) == TRAIN_SIZE + VAL_SIZE
    assert len(test_dataset) == TEST_SIZE

    assert len(train_indices) == TRAIN_SIZE
    assert len(val_indices) == VAL_SIZE

    assert len(set(train_indices)) == TRAIN_SIZE
    assert len(set(val_indices)) == VAL_SIZE

    train_set = set(train_indices)
    val_set = set(val_indices)

    assert train_set.isdisjoint(val_set)

    assert train_set | val_set == set(
        range(len(train_dataset))
    )

    assert tuple(train_dataset.classes) == CLASS_NAMES
    assert tuple(test_dataset.classes) == CLASS_NAMES

    assert train_dataset.data.shape[1:] == (
        IMAGE_SIZE,
        IMAGE_SIZE,
        IMAGE_CHANNELS,
    )

    assert test_dataset.data.shape[1:] == (
        IMAGE_SIZE,
        IMAGE_SIZE,
        IMAGE_CHANNELS,
    )

    targets = np.asarray(train_dataset.targets)

    assert np.all(
        count_classes(targets[train_indices])
        == TRAIN_SIZE // NUM_CLASSES
    )

    assert np.all(
        count_classes(targets[val_indices])
        == VAL_SIZE // NUM_CLASSES
    )

    assert np.all(
        count_classes(test_dataset.targets)
        == TEST_SIZE // NUM_CLASSES
    )

    # Проверка воспроизводимости разделения.

    repeated_train, repeated_val = make_split_indices(
        train_dataset.targets
    )

    assert train_indices == repeated_train
    assert val_indices == repeated_val

    print("DATASET SIZE TEST: OK")
    print("IMAGE SHAPE TEST: OK")
    print("CLASS BALANCE TEST: OK")
    print("DATA SPLIT INDEPENDENCE TEST: OK")
    print("SPLIT REPRODUCIBILITY TEST: OK")


# ============================================================
# 5. Основная функция проверки модуля
# ============================================================

def main():

    print("=" * 65)
    print("CIFAR-10 DATASET PREPARATION")
    print("=" * 65)

    print("Loading CIFAR-10 dataset...")

    train_dataset, test_dataset = load_raw_datasets()

    train_indices, val_indices = make_split_indices(
        train_dataset.targets
    )

    print()
    print(f"Original training set: {len(train_dataset)}")
    print(f"Training samples: {len(train_indices)}")
    print(f"Validation samples: {len(val_indices)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Image size: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Image channels: {IMAGE_CHANNELS}")
    print(f"Number of classes: {NUM_CLASSES}")

    print()
    print("DATASET CLASSES:")

    for index, (name, name_ru) in enumerate(
        zip(CLASS_NAMES, CLASS_NAMES_RU)
    ):
        print(f"{index}: {name} - {name_ru}")

    print()

    print_class_distribution(
        train_dataset,
        test_dataset,
        train_indices,
        val_indices,
    )

    print()

    validate_datasets(
        train_dataset,
        test_dataset,
        train_indices,
        val_indices,
    )

    print()
    print(f"Dataset directory: {DATA_DIR}")
    print("DATASET PREPARATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
