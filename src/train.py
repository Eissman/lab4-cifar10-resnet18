
"""
Лабораторная работа №4.
Обучение ResNet-18 на датасете CIFAR-10.

Поддерживаются два эксперимента:
1. Обучение без аугментации.
2. Обучение с аугментацией.
"""

import argparse
import csv
import math
import time

from copy import copy
from datetime import datetime

import torch

from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from torchvision.datasets import CIFAR10
from tqdm import tqdm

from src.config import (
    DATA_DIR,
    RESULTS_DIR,
    LOGS_DIR,
    SEED,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    MIN_LEARNING_RATE,
    WEIGHT_DECAY,
    NUM_WORKERS,
    PIN_MEMORY,
    PERSISTENT_WORKERS,
    USE_AMP,
    EXPERIMENTS,
    create_directories,
)

from src.utils import (
    set_seed,
    get_device,
    seed_worker,
    create_generator,
)

from src.data_loader import make_split_indices

from src.augmentation import (
    get_train_transform,
    get_evaluation_transform,
)

from src.model import create_model


# ============================================================
# 1. Создание загрузчиков данных
# ============================================================

def create_data_loaders(
    augmentation=False,
    smoke_test=False,
):
    """Создание независимых загрузчиков обучения и валидации."""

    raw_dataset = CIFAR10(
        root=str(DATA_DIR),
        train=True,
        download=False,
        transform=None,
    )

    train_indices, val_indices = make_split_indices(
        raw_dataset.targets
    )

    # Создаём отдельные объекты датасетов.
    # Изменение transform одного объекта
    # не изменяет transform другого.

    train_dataset = copy(raw_dataset)
    val_dataset = copy(raw_dataset)

    train_dataset.transform = get_train_transform(
        augmentation
    )

    val_dataset.transform = get_evaluation_transform()

    # Пробный запуск использует только два пакета
    # для обучения и два пакета для валидации.

    if smoke_test:

        train_indices = train_indices[:BATCH_SIZE * 2]
        val_indices = val_indices[:BATCH_SIZE * 2]

    train_subset = Subset(
        train_dataset,
        train_indices,
    )

    val_subset = Subset(
        val_dataset,
        val_indices,
    )

    loader_settings = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": (
            PIN_MEMORY
            and get_device().type == "cuda"
        ),
        "persistent_workers": (
            PERSISTENT_WORKERS
            and NUM_WORKERS > 0
        ),
        "worker_init_fn": seed_worker,
        "drop_last": False,
    }

    train_loader = DataLoader(
        train_subset,
        shuffle=True,
        generator=create_generator(SEED),
        **loader_settings,
    )

    val_loader = DataLoader(
        val_subset,
        shuffle=False,
        generator=create_generator(SEED + 1),
        **loader_settings,
    )

    return train_loader, val_loader


# ============================================================
# 2. Обучение или валидация одной эпохи
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    amp_enabled=False,
    description="Epoch",
):
    """Выполнение одной эпохи и вычисление метрик."""

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress = tqdm(
        loader,
        desc=description,
        dynamic_ncols=True,
        leave=False,
    )

    for images, labels in progress:

        images = images.to(
            device,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        if training:

            optimizer.zero_grad(
                set_to_none=True
            )

        # При валидации градиенты не вычисляются.

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels,
                )

            loss_value = loss.item()

            if not math.isfinite(loss_value):

                raise RuntimeError(
                    "Non-finite loss detected."
                )

            if training:

                if scaler is not None:

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                else:

                    loss.backward()
                    optimizer.step()

        predictions = outputs.detach().argmax(
            dim=1
        )

        batch_samples = labels.size(0)

        total_loss += (
            loss_value * batch_samples
        )

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += batch_samples

        progress.set_postfix({
            "loss": (
                f"{total_loss / total_samples:.4f}"
            ),
            "acc": (
                f"{100 * total_correct / total_samples:.2f}%"
            ),
        })

    if total_samples == 0:

        raise RuntimeError(
            "DataLoader contains no samples."
        )

    return {
        "loss": total_loss / total_samples,
        "accuracy": (
            100.0 * total_correct / total_samples
        ),
        "samples": total_samples,
    }


# ============================================================
# 3. Создание оптимизатора и планировщика
# ============================================================

def create_optimizer(model):

    return torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


def create_scheduler(optimizer, epochs):

    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=MIN_LEARNING_RATE,
    )


# ============================================================
# 4. Сохранение лучшей модели
# ============================================================

def save_checkpoint(
    model,
    experiment,
    epoch,
    validation_metrics,
):
    """Сохранение весов с лучшей точностью валидации."""

    path = EXPERIMENTS[experiment]["checkpoint"]

    checkpoint = {
        "experiment": experiment,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "val_accuracy": validation_metrics["accuracy"],
        "val_loss": validation_metrics["loss"],
    }

    temporary_path = path.with_suffix(".tmp")

    torch.save(
        checkpoint,
        temporary_path,
    )

    temporary_path.replace(path)

    print(f"Best checkpoint saved: {path.name}")

    return path


# ============================================================
# 5. Полноценное обучение модели
# ============================================================

def train_experiment(experiment):
    """Запуск полного эксперимента на 30 эпох."""

    create_directories()

    settings = EXPERIMENTS[experiment]

    augmentation = settings["augmentation"]

    history_path = (
        RESULTS_DIR / f"{experiment}_history.csv"
    )

    checkpoint_path = settings["checkpoint"]

    # Защита от случайной перезаписи результатов.

    if history_path.exists() or checkpoint_path.exists():

        raise FileExistsError(
            "Experiment results already exist. "
            "Back up the previous results before retraining."
        )

    set_seed(SEED)

    device = get_device()

    amp_enabled = (
        USE_AMP
        and device.type == "cuda"
    )

    model = create_model().to(device)

    train_loader, val_loader = create_data_loaders(
        augmentation=augmentation,
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = create_optimizer(model)

    scheduler = create_scheduler(
        optimizer,
        EPOCHS,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
        init_scale=1024.0,
    )

    best_val_accuracy = -1.0
    best_epoch = 0

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    log_directory = (
        LOGS_DIR / experiment / run_id
    )

    print("=" * 75)
    print(settings["name"])
    print("=" * 75)

    print(f"Device: {device}")
    print(f"Augmentation: {augmentation}")
    print(f"AMP: {amp_enabled}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")

    print(
        f"Training samples: "
        f"{len(train_loader.dataset)}"
    )

    print(
        f"Validation samples: "
        f"{len(val_loader.dataset)}"
    )

    print(
        f"Training batches: {len(train_loader)}"
    )

    print("-" * 75)

    columns = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "learning_rate",
        "epoch_seconds",
    ]

    start_time = time.perf_counter()

    with SummaryWriter(
        log_dir=str(log_directory)
    ) as writer:

        with history_path.open(
            "x",
            encoding="utf-8",
            newline="",
        ) as history_file:

            csv_writer = csv.DictWriter(
                history_file,
                fieldnames=columns,
            )

            csv_writer.writeheader()
            history_file.flush()

            for epoch in range(1, EPOCHS + 1):

                epoch_start = time.perf_counter()

                current_lr = (
                    optimizer.param_groups[0]["lr"]
                )

                train_metrics = run_epoch(
                    model=model,
                    loader=train_loader,
                    criterion=criterion,
                    device=device,
                    optimizer=optimizer,
                    scaler=scaler,
                    amp_enabled=amp_enabled,
                    description=(
                        f"Train {epoch}/{EPOCHS}"
                    ),
                )

                val_metrics = run_epoch(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    device=device,
                    amp_enabled=amp_enabled,
                    description=(
                        f"Validation {epoch}/{EPOCHS}"
                    ),
                )

                if device.type == "cuda":

                    torch.cuda.synchronize()

                epoch_seconds = (
                    time.perf_counter()
                    - epoch_start
                )

                scheduler.step()

                row = {
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_accuracy": train_metrics["accuracy"],
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "learning_rate": current_lr,
                    "epoch_seconds": epoch_seconds,
                }

                csv_writer.writerow(row)
                history_file.flush()

                writer.add_scalar(
                    "Loss/train",
                    row["train_loss"],
                    epoch,
                )

                writer.add_scalar(
                    "Loss/validation",
                    row["val_loss"],
                    epoch,
                )

                writer.add_scalar(
                    "Accuracy/train",
                    row["train_accuracy"],
                    epoch,
                )

                writer.add_scalar(
                    "Accuracy/validation",
                    row["val_accuracy"],
                    epoch,
                )

                writer.add_scalar(
                    "LearningRate",
                    current_lr,
                    epoch,
                )

                writer.flush()

                print(
                    f"Epoch {epoch:02d}/{EPOCHS} | "
                    f"Train Loss: {row['train_loss']:.4f} | "
                    f"Train Acc: {row['train_accuracy']:.2f}% | "
                    f"Val Loss: {row['val_loss']:.4f} | "
                    f"Val Acc: {row['val_accuracy']:.2f}% | "
                    f"Time: {epoch_seconds:.2f}s"
                )

                if (
                    val_metrics["accuracy"]
                    > best_val_accuracy
                ):

                    best_val_accuracy = (
                        val_metrics["accuracy"]
                    )

                    best_epoch = epoch

                    save_checkpoint(
                        model,
                        experiment,
                        epoch,
                        val_metrics,
                    )

    total_seconds = (
        time.perf_counter() - start_time
    )

    print("=" * 75)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print(f"Experiment: {experiment}")
    print(f"Best epoch: {best_epoch}")

    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy:.2f}%"
    )

    print(
        f"Total training time: "
        f"{total_seconds / 60:.2f} min"
    )

    print(f"History: {history_path}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"TensorBoard logs: {log_directory}")

    return {
        "experiment": experiment,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "training_seconds": total_seconds,
        "history_path": history_path,
        "checkpoint_path": checkpoint_path,
    }


# ============================================================
# 6. Пробная проверка обучения
# ============================================================

def smoke_test():
    """
    Проверка двух режимов обучения на небольшом
    количестве реальных изображений CIFAR-10.

    Итоговые модели и CSV-файлы не создаются.
    """

    device = get_device()

    amp_enabled = (
        USE_AMP
        and device.type == "cuda"
    )

    print("=" * 65)
    print("TRAINING MODULE SMOKE TEST")
    print("=" * 65)

    print(f"Device: {device}")
    print(f"AMP enabled: {amp_enabled}")

    for experiment, settings in EXPERIMENTS.items():

        set_seed(SEED)

        print()
        print("-" * 65)
        print(f"Experiment: {experiment}")
        print(
            f"Augmentation: "
            f"{settings['augmentation']}"
        )

        model = create_model().to(device)

        train_loader, val_loader = create_data_loaders(
            augmentation=settings["augmentation"],
            smoke_test=True,
        )

        optimizer = create_optimizer(model)

        criterion = nn.CrossEntropyLoss()

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=amp_enabled,
            init_scale=1024.0,
        )

        before = (
            model.fc.weight.detach().clone()
        )

        start = time.perf_counter()

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            amp_enabled=amp_enabled,
            description="Smoke train",
        )

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
            description="Smoke validation",
        )

        if device.type == "cuda":

            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        # Проверяем количество обработанных данных.

        assert train_metrics["samples"] == (
            BATCH_SIZE * 2
        )

        assert val_metrics["samples"] == (
            BATCH_SIZE * 2
        )

        # Проверяем корректность метрик.

        for metrics in (
            train_metrics,
            val_metrics,
        ):

            assert math.isfinite(
                metrics["loss"]
            )

            assert metrics["loss"] >= 0

            assert (
                0 <= metrics["accuracy"] <= 100
            )

        # Проверяем фактическое обновление весов.

        assert not torch.equal(
            before,
            model.fc.weight.detach(),
        )

        print(
            f"Training samples: "
            f"{train_metrics['samples']}"
        )

        print(
            f"Validation samples: "
            f"{val_metrics['samples']}"
        )

        print(
            f"Training loss: "
            f"{train_metrics['loss']:.4f}"
        )

        print(
            f"Training accuracy: "
            f"{train_metrics['accuracy']:.2f}%"
        )

        print(
            f"Validation loss: "
            f"{val_metrics['loss']:.4f}"
        )

        print(
            f"Validation accuracy: "
            f"{val_metrics['accuracy']:.2f}%"
        )

        print(f"Elapsed time: {elapsed:.2f}s")

        if device.type == "cuda":

            print(
                f"GPU allocated memory: "
                f"{torch.cuda.memory_allocated() / 1024**2:.2f} MiB"
            )

        print("DATA LOADER TEST: OK")
        print("TRAINING STEP TEST: OK")
        print("VALIDATION STEP TEST: OK")
        print("METRICS TEST: OK")
        print("WEIGHT UPDATE TEST: OK")
        print(f"{experiment.upper()} SMOKE TEST: OK")

        del model
        del optimizer
        del scaler
        del before
        del train_loader
        del val_loader

        if device.type == "cuda":

            torch.cuda.empty_cache()

    print()
    print("=" * 65)
    print("ALL TRAINING SMOKE TESTS PASSED")
    print("TRAINING MODULE READY")
    print("=" * 65)


# ============================================================
# 7. Управление запуском программы
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="CIFAR-10 ResNet-18 training"
    )

    parser.add_argument(
        "--experiment",
        choices=list(EXPERIMENTS.keys()),
        default=None,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    if args.smoke and args.experiment:

        parser.error(
            "Choose either --smoke or --experiment."
        )

    if args.experiment:

        train_experiment(args.experiment)

    else:

        smoke_test()


if __name__ == "__main__":
    main()
