
"""
Лабораторная работа №4.
Вспомогательные функции проекта.
"""

import random

import numpy as np
import torch

from src.config import SEED, DEVICE


# ============================================================
# 1. Настройка воспроизводимости экспериментов
# ============================================================

def set_seed(seed=SEED):
    """Фиксация генераторов случайных чисел."""

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 2. Выбор вычислительного устройства
# ============================================================

def get_device():
    """Выбор устройства для обучения модели."""

    if DEVICE == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Check PyTorch installation."
            )

        return torch.device("cuda")

    return torch.device("cpu")


# ============================================================
# 3. Настройка рабочих процессов DataLoader
# ============================================================

def seed_worker(worker_id):
    """Настройка случайного зерна рабочего процесса."""

    worker_seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_generator(seed=SEED):
    """Создание генератора для загрузчика данных."""

    generator = torch.Generator()
    generator.manual_seed(seed)

    return generator


# ============================================================
# 4. Информация о вычислительном устройстве
# ============================================================

def print_device_info():
    """Вывод информации об оборудовании."""

    device = get_device()

    print("=" * 60)
    print("COMPUTING DEVICE INFORMATION")
    print("=" * 60)

    print(f"PyTorch version: {torch.__version__}")
    print(f"Selected device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Random seed: {SEED}")

    if device.type == "cuda":

        properties = torch.cuda.get_device_properties(0)

        print(f"GPU: {properties.name}")
        print(f"CUDA version: {torch.version.cuda}")
        print(
            f"GPU memory: "
            f"{properties.total_memory / 1024**3:.2f} GB"
        )

        print(
            f"Compute capability: "
            f"{torch.cuda.get_device_capability(0)}"
        )

    print("=" * 60)


# ============================================================
# 5. Проверка вспомогательных функций
# ============================================================

def test_utils():

    set_seed()

    first = torch.rand(10)

    set_seed()

    second = torch.rand(10)

    assert torch.equal(first, second)

    device = get_device()

    tensor = torch.ones(3, 3, device=device)
    result = tensor * 2

    assert torch.all(result == 2).item()

    print("SEED REPRODUCIBILITY TEST: OK")
    print("DEVICE COMPUTATION TEST: OK")
    print("UTILS TEST: OK")


if __name__ == "__main__":

    set_seed()
    print_device_info()
    test_utils()
