
"""
Лабораторная работа №4.
Архитектура ResNet-18 для классификации CIFAR-10.
"""

import torch

from torch import nn
from torchvision.models import resnet18

from src.config import (
    NUM_CLASSES,
    IMAGE_SIZE,
    IMAGE_CHANNELS,
    SEED,
)

from src.utils import (
    set_seed,
    get_device,
)


# ============================================================
# 1. Создание нейронной сети
# ============================================================

def create_model(num_classes=NUM_CLASSES):
    """
    Создание ResNet-18, адаптированной под CIFAR-10.
    Обучение выполняется с нуля.
    """

    if num_classes <= 0:
        raise ValueError(
            "Number of classes must be positive."
        )

    model = resnet18(weights=None)

    # Адаптация первого свёрточного слоя
    # под изображения размером 32 x 32.

    model.conv1 = nn.Conv2d(
        in_channels=IMAGE_CHANNELS,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )

    # Удаляем начальное уменьшение размерности.

    model.maxpool = nn.Identity()

    # Заменяем выходной полносвязный слой.

    in_features = model.fc.in_features

    model.fc = nn.Linear(
        in_features=in_features,
        out_features=num_classes,
    )

    # Инициализация нового свёрточного слоя.

    nn.init.kaiming_normal_(
        model.conv1.weight,
        mode="fan_out",
        nonlinearity="relu",
    )

    return model


# ============================================================
# 2. Подсчёт параметров модели
# ============================================================

def count_parameters(model):
    """Подсчёт общего числа параметров."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def count_trainable_parameters(model):
    """Подсчёт обучаемых параметров."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def calculate_parameter_size_mb(model):
    """Размер параметров модели в МиБ."""

    total_bytes = sum(
        parameter.numel()
        * parameter.element_size()
        for parameter in model.parameters()
    )

    return total_bytes / (1024 ** 2)


# ============================================================
# 3. Анализ размерностей слоёв
# ============================================================

def inspect_model_shapes(model, device):
    """Проверка размерностей на основных этапах сети."""

    shapes = {}
    hooks = []

    def create_hook(name):

        def hook(module, inputs, output):
            shapes[name] = tuple(output.shape)

        return hook

    layers = {
        "Conv1": model.conv1,
        "Layer1": model.layer1,
        "Layer2": model.layer2,
        "Layer3": model.layer3,
        "Layer4": model.layer4,
        "Average pooling": model.avgpool,
        "Fully connected": model.fc,
    }

    for name, layer in layers.items():

        hook = layer.register_forward_hook(
            create_hook(name)
        )

        hooks.append(hook)

    sample = torch.randn(
        1,
        IMAGE_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
    )

    was_training = model.training
    model.eval()

    try:

        with torch.inference_mode():
            model(sample)

    finally:

        for hook in hooks:
            hook.remove()

        model.train(was_training)

    return shapes


# ============================================================
# 4. Проверка архитектуры
# ============================================================

def validate_architecture(model):
    """Проверка адаптации модели под CIFAR-10."""

    assert model.conv1.in_channels == IMAGE_CHANNELS

    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert model.conv1.padding == (1, 1)

    assert isinstance(
        model.maxpool,
        nn.Identity,
    )

    assert model.fc.in_features == 512
    assert model.fc.out_features == NUM_CLASSES

    assert len(model.layer1) == 2
    assert len(model.layer2) == 2
    assert len(model.layer3) == 2
    assert len(model.layer4) == 2

    print("MODEL ARCHITECTURE TEST: OK")


# ============================================================
# 5. Проверка прямого прохода
# ============================================================

def test_forward_pass(model, device):

    model.eval()

    batch_size = 8

    images = torch.randn(
        batch_size,
        IMAGE_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
    )

    with torch.inference_mode():

        outputs = model(images)

    assert outputs.shape == (
        batch_size,
        NUM_CLASSES,
    )

    assert torch.isfinite(
        outputs
    ).all().item()

    assert outputs.device == images.device

    print(f"Input shape: {tuple(images.shape)}")
    print(f"Output shape: {tuple(outputs.shape)}")
    print(f"Output device: {outputs.device}")

    print("FORWARD PASS TEST: OK")


# ============================================================
# 6. Проверка функции потерь и обратного прохода
# ============================================================

def test_backward_pass(model, device):

    model.train()

    model.zero_grad(set_to_none=True)

    images = torch.randn(
        8,
        IMAGE_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
    )

    labels = torch.randint(
        low=0,
        high=NUM_CLASSES,
        size=(8,),
        device=device,
    )

    criterion = nn.CrossEntropyLoss()

    outputs = model(images)

    loss = criterion(
        outputs,
        labels,
    )

    assert torch.isfinite(loss).item()

    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert len(gradients) > 0

    assert all(
        gradient is not None
        for gradient in gradients
    )

    assert all(
        torch.isfinite(
            gradient
        ).all().item()
        for gradient in gradients
    )

    print(f"Test loss: {loss.item():.6f}")

    print("LOSS FUNCTION TEST: OK")
    print("BACKWARD PASS TEST: OK")
    print("GRADIENT FINITENESS TEST: OK")

    model.zero_grad(set_to_none=True)


# ============================================================
# 7. Проверка одинаковой инициализации моделей
# ============================================================

def test_initialization_reproducibility():

    set_seed(SEED)

    first_model = create_model()

    set_seed(SEED)

    second_model = create_model()

    first_state = first_model.state_dict()
    second_state = second_model.state_dict()

    assert first_state.keys() == second_state.keys()

    assert all(
        torch.equal(
            first_state[name],
            second_state[name],
        )
        for name in first_state
    )

    print("MODEL INITIALIZATION TEST: OK")


# ============================================================
# 8. Проверка смешанной точности AMP
# ============================================================

def test_amp(model, device):

    if device.type != "cuda":

        print("AMP TEST: SKIPPED (CPU)")
        return

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler("cuda")

    images = torch.randn(
        8,
        IMAGE_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
    )

    labels = torch.randint(
        low=0,
        high=NUM_CLASSES,
        size=(8,),
        device=device,
    )

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
    ):

        outputs = model(images)

        loss = criterion(
            outputs,
            labels,
        )

    assert torch.isfinite(loss).item()

    scaler.scale(loss).backward()

    scaler.unscale_(optimizer)

    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    scaler.step(optimizer)
    scaler.update()

    torch.cuda.synchronize()

    assert all(
        torch.isfinite(parameter).all().item()
        for parameter in model.parameters()
    )

    print(f"AMP output dtype: {outputs.dtype}")
    print(f"AMP loss: {loss.item():.6f}")
    print("AMP TRAINING STEP TEST: OK")

    optimizer.zero_grad(set_to_none=True)


# ============================================================
# 9. Вывод информации о модели
# ============================================================

def print_model_information(model):

    print("-" * 65)
    print("MODEL INFORMATION")
    print("-" * 65)

    print("Architecture: ResNet-18")
    print("Adapted for: CIFAR-10")
    print("Pretrained weights: False")
    print(f"Input channels: {IMAGE_CHANNELS}")
    print(f"Input image size: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Output classes: {NUM_CLASSES}")

    print(
        f"Total parameters: "
        f"{count_parameters(model):,}"
    )

    print(
        f"Trainable parameters: "
        f"{count_trainable_parameters(model):,}"
    )

    print(
        f"Parameter memory: "
        f"{calculate_parameter_size_mb(model):.2f} MiB"
    )

    print("-" * 65)


# ============================================================
# 10. Основная функция
# ============================================================

def main():

    set_seed()

    device = get_device()

    print("=" * 65)
    print("CIFAR-10 RESNET-18 MODEL")
    print("=" * 65)

    print(f"Computing device: {device}")

    model = create_model().to(device)

    print_model_information(model)

    validate_architecture(model)

    print()
    print("LAYER OUTPUT SHAPES:")

    shapes = inspect_model_shapes(
        model,
        device,
    )

    for name, shape in shapes.items():

        print(f"{name:<22}: {shape}")

    print()
    print("-" * 65)
    print("RUNNING MODEL TESTS")
    print("-" * 65)

    test_forward_pass(
        model,
        device,
    )

    test_backward_pass(
        model,
        device,
    )

    test_initialization_reproducibility()

    test_amp(
        model,
        device,
    )

    print("=" * 65)
    print("ALL MODEL TESTS PASSED")
    print("MODEL MODULE COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
