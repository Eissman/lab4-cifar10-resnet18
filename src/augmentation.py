
"""
Лабораторная работа №4.
Аугментация изображений CIFAR-10.
"""

import torch

from PIL import Image
from torchvision import transforms

from src.config import (
    IMAGE_SIZE,
    IMAGE_CHANNELS,
    CIFAR10_MEAN,
    CIFAR10_STD,
    CROP_PADDING,
    ROTATION_DEGREES,
    HORIZONTAL_FLIP_PROB,
)

from src.utils import set_seed


# ============================================================
# 1. Преобразования без аугментации
# ============================================================

def get_baseline_transform():
    """
    Преобразования для обучения модели без аугментации.
    """

    return transforms.Compose([
        transforms.ToTensor(),

        transforms.Normalize(
            mean=CIFAR10_MEAN,
            std=CIFAR10_STD,
        ),
    ])


# ============================================================
# 2. Преобразования с аугментацией
# ============================================================

def get_augmented_transform():
    """
    Преобразования для обучения модели с аугментацией.
    """

    return transforms.Compose([
        transforms.RandomCrop(
            size=IMAGE_SIZE,
            padding=CROP_PADDING,
        ),

        transforms.RandomRotation(
            degrees=ROTATION_DEGREES,
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),

        transforms.RandomHorizontalFlip(
            p=HORIZONTAL_FLIP_PROB,
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=CIFAR10_MEAN,
            std=CIFAR10_STD,
        ),
    ])


# ============================================================
# 3. Преобразования для валидации и тестирования
# ============================================================

def get_evaluation_transform():
    """
    Детерминированные преобразования для оценки модели.
    """

    return get_baseline_transform()


# ============================================================
# 4. Выбор преобразования для эксперимента
# ============================================================

def get_train_transform(augmentation=False):
    """Выбор режима обработки обучающих изображений."""

    if augmentation:
        return get_augmented_transform()

    return get_baseline_transform()


# ============================================================
# 5. Обратная нормализация
# ============================================================

def denormalize(tensor):
    """
    Восстановление значений RGB для визуализации.
    Поддерживает тензоры CHW и NCHW.
    """

    if tensor.ndim not in (3, 4):
        raise ValueError(
            "Expected a CHW or NCHW tensor."
        )

    if tensor.shape[-3] != IMAGE_CHANNELS:
        raise ValueError(
            "Expected a three-channel RGB tensor."
        )

    mean = torch.tensor(
        CIFAR10_MEAN,
        dtype=tensor.dtype,
        device=tensor.device,
    ).view(IMAGE_CHANNELS, 1, 1)

    std = torch.tensor(
        CIFAR10_STD,
        dtype=tensor.dtype,
        device=tensor.device,
    ).view(IMAGE_CHANNELS, 1, 1)

    restored = tensor * std + mean

    return restored.clamp(0.0, 1.0)


# ============================================================
# 6. Преобразования для визуального сравнения
# ============================================================

def get_visualization_transforms():
    """
    Отдельные операции для демонстрации аугментации.
    """

    return {
        "Original": transforms.ToTensor(),

        "RandomCrop": transforms.Compose([
            transforms.RandomCrop(
                size=IMAGE_SIZE,
                padding=CROP_PADDING,
            ),
            transforms.ToTensor(),
        ]),

        "RandomRotation": transforms.Compose([
            transforms.RandomRotation(
                degrees=ROTATION_DEGREES,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
        ]),

        "HorizontalFlip": transforms.Compose([
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
        ]),

        "Combined": transforms.Compose([
            transforms.RandomCrop(
                size=IMAGE_SIZE,
                padding=CROP_PADDING,
            ),
            transforms.RandomRotation(
                degrees=ROTATION_DEGREES,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(
                p=HORIZONTAL_FLIP_PROB,
            ),
            transforms.ToTensor(),
        ]),
    }


# ============================================================
# 7. Проверка размерности изображений
# ============================================================

def validate_tensor(tensor):
    """Проверка корректности преобразованного изображения."""

    assert isinstance(tensor, torch.Tensor)

    assert tensor.shape == (
        IMAGE_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    assert tensor.dtype == torch.float32

    assert torch.isfinite(tensor).all().item()


# ============================================================
# 8. Тестирование преобразований
# ============================================================

def test_transforms():

    set_seed()

    # Создаём цветное тестовое изображение.

    image_tensor = torch.rand(
        IMAGE_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    image = transforms.ToPILImage()(image_tensor)

    assert isinstance(image, Image.Image)

    baseline_transform = get_baseline_transform()
    augmented_transform = get_augmented_transform()
    evaluation_transform = get_evaluation_transform()

    baseline = baseline_transform(image)
    augmented = augmented_transform(image)
    evaluation = evaluation_transform(image)

    # Проверяем размерность и тип данных.

    validate_tensor(baseline)
    validate_tensor(augmented)
    validate_tensor(evaluation)

    print("BASELINE TRANSFORM TEST: OK")
    print("AUGMENTED TRANSFORM TEST: OK")
    print("EVALUATION TRANSFORM TEST: OK")

    # Проверяем отсутствие случайности при оценке.

    repeated_evaluation = evaluation_transform(image)

    assert torch.equal(
        evaluation,
        repeated_evaluation,
    )

    assert torch.equal(
        baseline,
        evaluation,
    )

    print("EVALUATION DETERMINISM TEST: OK")

    # Проверяем разнообразие аугментации.

    augmented_samples = [
        augmented_transform(image)
        for _ in range(5)
    ]

    assert any(
        not torch.equal(
            augmented_samples[0],
            sample,
        )
        for sample in augmented_samples[1:]
    )

    print("AUGMENTATION VARIABILITY TEST: OK")

    # Проверяем воспроизводимость аугментации.

    set_seed()
    first = augmented_transform(image)

    set_seed()
    second = augmented_transform(image)

    assert torch.equal(first, second)

    print("AUGMENTATION REPRODUCIBILITY TEST: OK")

    # Проверяем обратную нормализацию.

    restored = denormalize(baseline)

    original = transforms.ToTensor()(image)

    assert torch.allclose(
        restored,
        original,
        atol=1e-6,
    )

    assert restored.min().item() >= 0.0
    assert restored.max().item() <= 1.0

    print("DENORMALIZATION TEST: OK")

    # Проверяем пакет изображений.

    batch = torch.stack([
        baseline,
        evaluation,
    ])

    restored_batch = denormalize(batch)

    assert restored_batch.shape == (
        2,
        IMAGE_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    print("BATCH DENORMALIZATION TEST: OK")

    # Проверяем преобразования для визуализации.

    for name, transform in (
        get_visualization_transforms().items()
    ):
        transformed = transform(image)

        validate_tensor(transformed)

        assert transformed.min().item() >= 0.0
        assert transformed.max().item() <= 1.0

        print(f"VISUALIZATION {name}: OK")

    print()
    print("ALL AUGMENTATION TESTS PASSED")


# ============================================================
# 9. Вывод информации
# ============================================================

def main():

    print("=" * 65)
    print("CIFAR-10 IMAGE AUGMENTATION")
    print("=" * 65)

    print(f"Image size: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Crop padding: {CROP_PADDING}")
    print(f"Rotation degrees: {ROTATION_DEGREES}")
    print(
        f"Horizontal flip probability: "
        f"{HORIZONTAL_FLIP_PROB}"
    )

    print(f"Normalization mean: {CIFAR10_MEAN}")
    print(f"Normalization std: {CIFAR10_STD}")

    print()
    print("BASELINE PIPELINE:")
    print(get_baseline_transform())

    print()
    print("AUGMENTED PIPELINE:")
    print(get_augmented_transform())

    print()
    print("EVALUATION PIPELINE:")
    print(get_evaluation_transform())

    print()
    print("-" * 65)
    print("RUNNING AUGMENTATION TESTS")
    print("-" * 65)

    test_transforms()

    print("=" * 65)
    print("AUGMENTATION MODULE COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
