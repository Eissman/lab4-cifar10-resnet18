
"""
Лабораторная работа №4.
Автоматизированное тестирование проекта CIFAR10_ResNet18.
"""

import math

import numpy as np
import pytest
import torch

from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

from src.config import (
    SEED,
    IMAGE_SIZE,
    IMAGE_CHANNELS,
    NUM_CLASSES,
    TRAIN_SIZE,
    VAL_SIZE,
    TEST_SIZE,
    CLASS_NAMES,
    RESULTS_DIR,
    EXPERIMENTS,
    validate_config,
)

from src.utils import set_seed

from src.data_loader import (
    make_split_indices,
    count_classes,
)

from src.augmentation import (
    get_baseline_transform,
    get_augmented_transform,
    get_evaluation_transform,
    denormalize,
)

from src.model import (
    create_model,
    count_parameters,
    count_trainable_parameters,
)

from src.train import (
    run_epoch,
    create_optimizer,
)

from src.evaluate import load_trained_model

from src.experiments import (
    load_results,
    validate_results,
)


# ============================================================
# 1. Подготовка тестового окружения
# ============================================================

@pytest.fixture(scope="session", autouse=True)
def configure_threads():

    previous_threads = torch.get_num_threads()

    torch.set_num_threads(2)

    yield

    torch.set_num_threads(previous_threads)


@pytest.fixture
def sample_image():

    generator = np.random.default_rng(SEED)

    pixels = generator.integers(
        0,
        256,
        size=(
            IMAGE_SIZE,
            IMAGE_SIZE,
            IMAGE_CHANNELS,
        ),
        dtype=np.uint8,
    )

    return Image.fromarray(pixels)


# ============================================================
# 2. Проверка конфигурации
# ============================================================

def test_configuration():

    validate_config()

    assert NUM_CLASSES == 10
    assert IMAGE_SIZE == 32
    assert IMAGE_CHANNELS == 3

    assert len(EXPERIMENTS) == 2


# ============================================================
# 3. Воспроизводимость
# ============================================================

def test_seed_reproducibility():

    set_seed(SEED)
    first = torch.rand(20)

    set_seed(SEED)
    second = torch.rand(20)

    assert torch.equal(first, second)


# ============================================================
# 4. Разделение датасета
# ============================================================

def test_dataset_split():

    targets = np.repeat(
        np.arange(NUM_CLASSES),
        5000,
    )

    train_indices, val_indices = (
        make_split_indices(targets)
    )

    assert len(train_indices) == TRAIN_SIZE
    assert len(val_indices) == VAL_SIZE

    assert len(set(train_indices)) == TRAIN_SIZE
    assert len(set(val_indices)) == VAL_SIZE

    assert set(train_indices).isdisjoint(
        val_indices
    )

    assert len(
        set(train_indices) | set(val_indices)
    ) == 50000

    repeated_train, repeated_val = (
        make_split_indices(targets)
    )

    assert train_indices == repeated_train
    assert val_indices == repeated_val


def test_class_balance():

    targets = np.repeat(
        np.arange(NUM_CLASSES),
        5000,
    )

    train_indices, val_indices = (
        make_split_indices(targets)
    )

    train_counts = count_classes(
        targets[train_indices]
    )

    val_counts = count_classes(
        targets[val_indices]
    )

    assert np.all(train_counts == 4000)
    assert np.all(val_counts == 1000)


# ============================================================
# 5. Проверка обработки изображений
# ============================================================

def test_baseline_transform(sample_image):

    transform = get_baseline_transform()

    first = transform(sample_image)
    second = transform(sample_image)

    assert first.shape == (3, 32, 32)
    assert first.dtype == torch.float32

    assert torch.isfinite(first).all().item()

    assert torch.equal(first, second)

    evaluation = get_evaluation_transform()(
        sample_image
    )

    assert torch.equal(first, evaluation)


def test_augmented_transform(sample_image):

    transform = get_augmented_transform()

    result = transform(sample_image)

    assert result.shape == (3, 32, 32)

    assert result.dtype == torch.float32

    assert torch.isfinite(result).all().item()


def test_augmentation_reproducibility(sample_image):

    transform = get_augmented_transform()

    set_seed(SEED)
    first = transform(sample_image)

    set_seed(SEED)
    second = transform(sample_image)

    assert torch.equal(first, second)

    samples = [
        transform(sample_image)
        for _ in range(5)
    ]

    assert any(
        not torch.equal(samples[0], sample)
        for sample in samples[1:]
    )


def test_denormalization(sample_image):

    normalized = get_baseline_transform()(
        sample_image
    )

    restored = denormalize(normalized)

    original = transforms.ToTensor()(
        sample_image
    )

    assert torch.allclose(
        restored,
        original,
        atol=1e-6,
    )

    batch = torch.stack([
        normalized,
        normalized,
    ])

    restored_batch = denormalize(batch)

    assert restored_batch.shape == (
        2, 3, 32, 32
    )


# ============================================================
# 6. Проверка архитектуры ResNet-18
# ============================================================

def test_model_architecture():

    model = create_model()

    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)

    assert isinstance(
        model.maxpool,
        nn.Identity,
    )

    assert model.fc.out_features == NUM_CLASSES

    assert count_parameters(model) == 11173962

    assert count_trainable_parameters(
        model
    ) == count_parameters(model)


def test_model_initialization():

    set_seed(SEED)
    first = create_model()

    set_seed(SEED)
    second = create_model()

    first_state = first.state_dict()
    second_state = second.state_dict()

    assert first_state.keys() == second_state.keys()

    assert all(
        torch.equal(
            first_state[name],
            second_state[name],
        )
        for name in first_state
    )


def test_model_forward_pass():

    model = create_model()
    model.eval()

    images = torch.randn(
        2, 3, 32, 32
    )

    with torch.inference_mode():

        outputs = model(images)

    assert outputs.shape == (
        2, NUM_CLASSES
    )

    assert torch.isfinite(outputs).all().item()


# ============================================================
# 7. Проверка обучения и вычисления метрик
# ============================================================

def test_validation_metrics():

    model = nn.Linear(2, 2)

    with torch.no_grad():

        model.weight.zero_()
        model.bias.zero_()

    inputs = torch.ones(4, 2)

    labels = torch.tensor([
        0, 1, 0, 1
    ])

    loader = DataLoader(
        TensorDataset(inputs, labels),
        batch_size=2,
    )

    before = model.weight.detach().clone()

    metrics = run_epoch(
        model=model,
        loader=loader,
        criterion=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
        amp_enabled=False,
        description="Validation test",
    )

    assert metrics["samples"] == 4

    assert metrics["accuracy"] == 50.0

    assert math.isclose(
        metrics["loss"],
        math.log(2),
        abs_tol=1e-6,
    )

    assert torch.equal(
        before,
        model.weight.detach(),
    )


def test_training_updates_weights():

    model = nn.Linear(2, 2)

    with torch.no_grad():

        model.weight.zero_()
        model.bias.zero_()

    inputs = torch.ones(4, 2)

    labels = torch.ones(
        4,
        dtype=torch.long,
    )

    loader = DataLoader(
        TensorDataset(inputs, labels),
        batch_size=2,
    )

    optimizer = create_optimizer(model)

    before = model.weight.detach().clone()

    metrics = run_epoch(
        model=model,
        loader=loader,
        criterion=nn.CrossEntropyLoss(),
        device=torch.device("cpu"),
        optimizer=optimizer,
        amp_enabled=False,
        description="Training test",
    )

    assert metrics["samples"] == 4

    assert math.isfinite(metrics["loss"])

    assert 0 <= metrics["accuracy"] <= 100

    assert not torch.equal(
        before,
        model.weight.detach(),
    )


# ============================================================
# 8. Проверка сохранённых результатов
# ============================================================

def test_saved_experiment_results():

    results = load_results()

    validate_results(*results)


def test_paired_predictions():

    (
        histories,
        matrices,
        class_metrics,
        predictions,
        summary,
    ) = load_results()

    baseline = predictions["baseline"]
    augmented = predictions["augmented"]

    actual = baseline[
        "actual_label"
    ].to_numpy()

    assert np.array_equal(
        actual,
        augmented["actual_label"].to_numpy(),
    )

    baseline_correct = (
        baseline["predicted_label"].to_numpy()
        == actual
    )

    augmented_correct = (
        augmented["predicted_label"].to_numpy()
        == actual
    )

    both_correct = int(np.sum(
        baseline_correct & augmented_correct
    ))

    augmented_only = int(np.sum(
        ~baseline_correct & augmented_correct
    ))

    baseline_only = int(np.sum(
        baseline_correct & ~augmented_correct
    ))

    both_incorrect = int(np.sum(
        ~baseline_correct & ~augmented_correct
    ))

    assert (
        both_correct
        + augmented_only
        + baseline_only
        + both_incorrect
    ) == TEST_SIZE

    assert (
        both_correct + baseline_only
    ) == summary.loc[
        "baseline",
        "correct_predictions",
    ]

    assert (
        both_correct + augmented_only
    ) == summary.loc[
        "augmented",
        "correct_predictions",
    ]


# ============================================================
# 9. Проверка графических материалов
# ============================================================

def test_visualization_files():

    filenames = [
        "dataset_samples.png",
        "augmentation_examples.png",
        "class_distribution.png",
        "training_comparison.png",
        "test_comparison.png",
        "confusion_matrices.png",
        "class_metrics_comparison.png",
        "prediction_examples.png",
    ]

    for filename in filenames:

        path = RESULTS_DIR / filename

        assert path.exists()
        assert path.stat().st_size > 0

        with Image.open(path) as image:

            assert image.format == "PNG"

            assert image.width > 0
            assert image.height > 0

            image.verify()


# ============================================================
# 10. Проверка сохранённых моделей
# ============================================================

@pytest.mark.parametrize(
    "experiment",
    ["baseline", "augmented"],
)
def test_saved_checkpoint(experiment):

    paths = [
        settings["checkpoint"]
        for settings in EXPERIMENTS.values()
    ]

    if not any(path.exists() for path in paths):

        pytest.skip(
            "Model weights are not included "
            "in the lightweight archive."
        )

    checkpoint_path = (
        EXPERIMENTS[experiment]["checkpoint"]
    )

    assert checkpoint_path.exists()

    model, checkpoint, history = (
        load_trained_model(
            experiment,
            torch.device("cpu"),
        )
    )

    assert checkpoint["experiment"] == experiment

    assert checkpoint["val_accuracy"] == pytest.approx(
        history["val_accuracy"].max()
    )

    assert model.fc.out_features == NUM_CLASSES

    assert not model.training
