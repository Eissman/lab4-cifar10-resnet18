
"""
Лабораторная работа №4.
Создание CNN для классификации изображений CIFAR-10.

Модуль конфигурации проекта.
"""

from pathlib import Path


# ============================================================
# 1. Пути проекта
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
LOGS_DIR = ROOT_DIR / "logs"


# ============================================================
# 2. Общие настройки
# ============================================================

PROJECT_NAME = "CIFAR10_ResNet18"
SEED = 42
DEVICE = "cuda"
USE_AMP = True


# ============================================================
# 3. Настройки датасета CIFAR-10
# ============================================================

DATASET_NAME = "CIFAR-10"

IMAGE_SIZE = 32
IMAGE_CHANNELS = 3
NUM_CLASSES = 10

TRAIN_SIZE = 40000
VAL_SIZE = 10000
TEST_SIZE = 10000

CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

CLASS_NAMES_RU = (
    "Самолёт",
    "Автомобиль",
    "Птица",
    "Кошка",
    "Олень",
    "Собака",
    "Лягушка",
    "Лошадь",
    "Корабль",
    "Грузовик",
)


# ============================================================
# 4. Нормализация изображений
# ============================================================

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


# ============================================================
# 5. Настройки аугментации
# ============================================================

CROP_PADDING = 4
ROTATION_DEGREES = 15
HORIZONTAL_FLIP_PROB = 0.5


# ============================================================
# 6. Гиперпараметры обучения
# ============================================================

MODEL_NAME = "ResNet18"

EPOCHS = 30
BATCH_SIZE = 128

LEARNING_RATE = 0.001
MIN_LEARNING_RATE = 0.000001

WEIGHT_DECAY = 0.0005

OPTIMIZER_NAME = "AdamW"
LOSS_NAME = "CrossEntropyLoss"
SCHEDULER_NAME = "CosineAnnealingLR"


# ============================================================
# 7. Настройки загрузчиков данных
# ============================================================

NUM_WORKERS = 4
PIN_MEMORY = True
PERSISTENT_WORKERS = True


# ============================================================
# 8. Сравнительные эксперименты
# ============================================================

EXPERIMENTS = {
    "baseline": {
        "name": "ResNet18 without augmentation",
        "augmentation": False,
        "checkpoint": MODELS_DIR / "baseline_best.pth",
    },
    "augmented": {
        "name": "ResNet18 with augmentation",
        "augmentation": True,
        "checkpoint": MODELS_DIR / "augmented_best.pth",
    },
}


# ============================================================
# 9. Настройки визуализации
# ============================================================

FIGURE_DPI = 150
FIGURE_FORMAT = "png"

SAMPLE_IMAGES_COUNT = 20
AUGMENTATION_EXAMPLES = 5


# ============================================================
# 10. Создание рабочих директорий
# ============================================================

def create_directories():
    """Создание необходимых директорий проекта."""

    for directory in (
        DATA_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 11. Проверка конфигурации
# ============================================================

def validate_config():
    """Проверка корректности основных параметров."""

    assert TRAIN_SIZE + VAL_SIZE == 50000
    assert TEST_SIZE == 10000

    assert NUM_CLASSES == len(CLASS_NAMES)
    assert NUM_CLASSES == len(CLASS_NAMES_RU)

    assert IMAGE_CHANNELS == len(CIFAR10_MEAN)
    assert IMAGE_CHANNELS == len(CIFAR10_STD)
    assert all(value > 0 for value in CIFAR10_STD)

    assert BATCH_SIZE > 0
    assert EPOCHS > 0
    assert NUM_WORKERS >= 0

    assert LEARNING_RATE > 0
    assert 0 <= MIN_LEARNING_RATE <= LEARNING_RATE

    assert 0 <= HORIZONTAL_FLIP_PROB <= 1

    print("CONFIGURATION TEST: OK")


# ============================================================
# 12. Вывод конфигурации
# ============================================================

def print_config():
    """Отображение основных параметров проекта."""

    print("=" * 60)
    print("LABORATORY WORK No. 4")
    print("CNN IMAGE CLASSIFICATION")
    print("=" * 60)

    print(f"Project: {PROJECT_NAME}")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Random seed: {SEED}")

    print("-" * 60)

    print(f"Training samples: {TRAIN_SIZE}")
    print(f"Validation samples: {VAL_SIZE}")
    print(f"Test samples: {TEST_SIZE}")
    print(f"Number of classes: {NUM_CLASSES}")

    print("-" * 60)

    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")
    print(f"Optimizer: {OPTIMIZER_NAME}")
    print(f"Loss function: {LOSS_NAME}")
    print(f"Scheduler: {SCHEDULER_NAME}")
    print(f"AMP enabled: {USE_AMP}")
    print(f"Data loader workers: {NUM_WORKERS}")

    print("-" * 60)

    print(f"Random crop padding: {CROP_PADDING}")
    print(f"Rotation degrees: {ROTATION_DEGREES}")
    print(f"Horizontal flip probability: {HORIZONTAL_FLIP_PROB}")

    print("-" * 60)

    print(f"Experiments: {len(EXPERIMENTS)}")
    print(f"Total training epochs: {EPOCHS * len(EXPERIMENTS)}")

    print("=" * 60)


if __name__ == "__main__":
    create_directories()
    validate_config()
    print_config()
