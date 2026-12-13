
"""
Лабораторная работа №4.
Независимое тестирование обученных моделей ResNet-18.
"""

import math
import time

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from tqdm import tqdm

from src.config import (
    DATA_DIR,
    RESULTS_DIR,
    CLASS_NAMES,
    NUM_CLASSES,
    TEST_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
    PIN_MEMORY,
    PERSISTENT_WORKERS,
    USE_AMP,
    EPOCHS,
    SEED,
    EXPERIMENTS,
    create_directories,
)

from src.utils import (
    set_seed,
    get_device,
    seed_worker,
    create_generator,
)

from src.augmentation import (
    get_evaluation_transform,
)

from src.model import create_model


# ============================================================
# 1. Создание тестового загрузчика
# ============================================================

def create_test_loader(device):

    dataset = CIFAR10(
        root=str(DATA_DIR),
        train=False,
        download=False,
        transform=get_evaluation_transform(),
    )

    assert len(dataset) == TEST_SIZE

    assert tuple(dataset.classes) == CLASS_NAMES

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            PIN_MEMORY
            and device.type == "cuda"
        ),
        persistent_workers=(
            PERSISTENT_WORKERS
            and NUM_WORKERS > 0
        ),
        worker_init_fn=seed_worker,
        generator=create_generator(SEED + 2),
        drop_last=False,
    )

    return loader


# ============================================================
# 2. Загрузка и проверка сохранённой модели
# ============================================================

def load_trained_model(experiment, device):

    checkpoint_path = (
        EXPERIMENTS[experiment]["checkpoint"]
    )

    history_path = (
        RESULTS_DIR / f"{experiment}_history.csv"
    )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if not history_path.exists():

        raise FileNotFoundError(
            f"History not found: {history_path}"
        )

    history = pd.read_csv(history_path)

    assert len(history) == EPOCHS

    assert history["epoch"].tolist() == list(
        range(1, EPOCHS + 1)
    )

    best_row = history.loc[
        history["val_accuracy"].idxmax()
    ]

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["experiment"] == experiment

    assert checkpoint["epoch"] == int(
        best_row["epoch"]
    )

    assert math.isclose(
        checkpoint["val_accuracy"],
        float(best_row["val_accuracy"]),
        abs_tol=1e-8,
    )

    assert math.isclose(
        checkpoint["val_loss"],
        float(best_row["val_loss"]),
        abs_tol=1e-8,
    )

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"Best epoch: {checkpoint['epoch']}")

    print(
        f"Best validation accuracy: "
        f"{checkpoint['val_accuracy']:.2f}%"
    )

    print("CHECKPOINT VALIDATION: OK")

    return model, checkpoint, history


# ============================================================
# 3. Выполнение тестирования
# ============================================================

@torch.inference_mode()
def evaluate_model(model, loader, device):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    amp_enabled = (
        USE_AMP
        and device.type == "cuda"
    )

    all_targets = []
    all_predictions = []
    all_confidences = []

    total_loss = 0.0
    total_samples = 0

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    progress = tqdm(
        loader,
        desc="Testing",
        dynamic_ncols=True,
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

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                "Non-finite test loss."
            )

        probabilities = torch.softmax(
            outputs.float(),
            dim=1,
        )

        confidence, predictions = (
            probabilities.max(dim=1)
        )

        batch_samples = labels.size(0)

        total_loss += (
            loss.item() * batch_samples
        )

        total_samples += batch_samples

        all_targets.extend(
            labels.cpu().tolist()
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_confidences.extend(
            confidence.cpu().tolist()
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = (
        time.perf_counter() - start_time
    )

    assert total_samples == TEST_SIZE

    targets = np.asarray(all_targets)
    predictions = np.asarray(all_predictions)
    confidences = np.asarray(all_confidences)

    assert len(targets) == TEST_SIZE
    assert len(predictions) == TEST_SIZE

    assert np.isfinite(confidences).all()

    assert np.all(
        (predictions >= 0)
        & (predictions < NUM_CLASSES)
    )

    assert np.all(
        (confidences >= 0)
        & (confidences <= 1)
    )

    labels = list(range(NUM_CLASSES))

    metrics = {
        "test_samples": total_samples,

        "test_loss": (
            total_loss / total_samples
        ),

        "test_accuracy": (
            accuracy_score(
                targets,
                predictions,
            ) * 100
        ),

        "precision_macro": (
            precision_score(
                targets,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            ) * 100
        ),

        "recall_macro": (
            recall_score(
                targets,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            ) * 100
        ),

        "f1_macro": (
            f1_score(
                targets,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            ) * 100
        ),

        "correct_predictions": int(
            np.sum(targets == predictions)
        ),

        "incorrect_predictions": int(
            np.sum(targets != predictions)
        ),

        "test_seconds": elapsed,

        "images_per_second": (
            total_samples / elapsed
        ),
    }

    return (
        metrics,
        targets,
        predictions,
        confidences,
    )


# ============================================================
# 4. Сохранение подробных результатов
# ============================================================

def save_evaluation_results(
    experiment,
    targets,
    predictions,
    confidences,
):

    labels = list(range(NUM_CLASSES))

    # Матрица ошибок.

    matrix = confusion_matrix(
        targets,
        predictions,
        labels=labels,
    )

    assert matrix.shape == (
        NUM_CLASSES,
        NUM_CLASSES,
    )

    assert matrix.sum() == TEST_SIZE

    assert matrix.trace() == np.sum(
        targets == predictions
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    matrix_df.index.name = "actual_class"

    matrix_path = (
        RESULTS_DIR
        / f"{experiment}_confusion_matrix.csv"
    )

    matrix_df.to_csv(
        matrix_path,
        encoding="utf-8",
    )

    # Метрики каждого класса.

    report = classification_report(
        targets,
        predictions,
        labels=labels,
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )

    class_rows = []

    for name in CLASS_NAMES:

        values = report[name]

        class_rows.append({
            "class": name,

            "precision": (
                values["precision"] * 100
            ),

            "recall": (
                values["recall"] * 100
            ),

            "f1_score": (
                values["f1-score"] * 100
            ),

            "support": int(
                values["support"]
            ),
        })

    class_path = (
        RESULTS_DIR
        / f"{experiment}_class_metrics.csv"
    )

    pd.DataFrame(class_rows).to_csv(
        class_path,
        index=False,
        encoding="utf-8",
    )

    # Предсказания для всех тестовых изображений.

    predictions_df = pd.DataFrame({
        "image_index": np.arange(len(targets)),
        "actual_label": targets,
        "predicted_label": predictions,

        "confidence": np.round(
            confidences,
            6,
        ),

        "correct": targets == predictions,
    })

    predictions_path = (
        RESULTS_DIR
        / f"{experiment}_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8",
    )

    print()
    print("SAVED EVALUATION FILES:")

    for path in (
        matrix_path,
        class_path,
        predictions_path,
    ):

        print(f"Saved: {path.name}")

    print("CONFUSION MATRIX TEST: OK")
    print("PREDICTION COUNT TEST: OK")


# ============================================================
# 5. Тестирование одного эксперимента
# ============================================================

def evaluate_experiment(
    experiment,
    loader,
    device,
):

    print()
    print("=" * 70)
    print(EXPERIMENTS[experiment]["name"])
    print("=" * 70)

    model, checkpoint, history = (
        load_trained_model(
            experiment,
            device,
        )
    )

    (
        metrics,
        targets,
        predictions,
        confidences,
    ) = evaluate_model(
        model,
        loader,
        device,
    )

    metrics.update({
        "experiment": experiment,

        "best_epoch": checkpoint["epoch"],

        "best_val_accuracy": (
            checkpoint["val_accuracy"]
        ),

        "best_val_loss": (
            checkpoint["val_loss"]
        ),

        "final_train_accuracy": float(
            history.iloc[-1]["train_accuracy"]
        ),

        "final_val_accuracy": float(
            history.iloc[-1]["val_accuracy"]
        ),

        "total_epoch_seconds": float(
            history["epoch_seconds"].sum()
        ),
    })

    print()
    print("-" * 70)
    print("TEST RESULTS")
    print("-" * 70)

    print(
        f"Test samples: "
        f"{metrics['test_samples']}"
    )

    print(
        f"Test accuracy: "
        f"{metrics['test_accuracy']:.2f}%"
    )

    print(
        f"Test loss: "
        f"{metrics['test_loss']:.6f}"
    )

    print(
        f"Precision (macro): "
        f"{metrics['precision_macro']:.2f}%"
    )

    print(
        f"Recall (macro): "
        f"{metrics['recall_macro']:.2f}%"
    )

    print(
        f"F1-score (macro): "
        f"{metrics['f1_macro']:.2f}%"
    )

    print(
        f"Correct predictions: "
        f"{metrics['correct_predictions']}"
    )

    print(
        f"Incorrect predictions: "
        f"{metrics['incorrect_predictions']}"
    )

    print(
        f"Test time: "
        f"{metrics['test_seconds']:.2f}s"
    )

    print(
        f"Images per second: "
        f"{metrics['images_per_second']:.2f}"
    )

    save_evaluation_results(
        experiment,
        targets,
        predictions,
        confidences,
    )

    del model
    del checkpoint

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print()
    print(f"{experiment.upper()} EVALUATION: OK")

    return metrics


# ============================================================
# 6. Сравнение итоговых результатов
# ============================================================

def save_comparison(results):

    summary = pd.DataFrame(results)

    columns = [
        "experiment",
        "best_epoch",
        "best_val_accuracy",
        "best_val_loss",
        "final_train_accuracy",
        "final_val_accuracy",
        "test_accuracy",
        "test_loss",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "test_samples",
        "correct_predictions",
        "incorrect_predictions",
        "total_epoch_seconds",
        "test_seconds",
        "images_per_second",
    ]

    summary = summary[columns]

    summary_path = (
        RESULTS_DIR / "test_comparison.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8",
    )

    baseline = summary.loc[
        summary["experiment"] == "baseline"
    ].iloc[0]

    augmented = summary.loc[
        summary["experiment"] == "augmented"
    ].iloc[0]

    accuracy_gain = (
        augmented["test_accuracy"]
        - baseline["test_accuracy"]
    )

    additional_correct = int(
        augmented["correct_predictions"]
        - baseline["correct_predictions"]
    )

    print()
    print("=" * 70)
    print("FINAL TEST COMPARISON")
    print("=" * 70)

    comparison_columns = [
        "experiment",
        "test_accuracy",
        "test_loss",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]

    print(
        summary[comparison_columns].to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    print("-" * 70)

    print(
        f"Accuracy gain: "
        f"{accuracy_gain:+.2f} percentage points"
    )

    print(
        f"Additional correct predictions: "
        f"{additional_correct:+d}"
    )

    print(f"Summary saved: {summary_path}")

    print("FINAL COMPARISON TEST: OK")


# ============================================================
# 7. Основная функция
# ============================================================

def main():

    create_directories()
    set_seed(SEED)

    device = get_device()

    print("=" * 70)
    print("CIFAR-10 INDEPENDENT MODEL EVALUATION")
    print("=" * 70)

    print(f"Device: {device}")
    print("Dataset: CIFAR-10 test set")

    loader = create_test_loader(device)

    print(f"Test images: {len(loader.dataset)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Test batches: {len(loader)}")

    print("Random test augmentation: False")

    results = []

    for experiment in EXPERIMENTS:

        metrics = evaluate_experiment(
            experiment,
            loader,
            device,
        )

        results.append(metrics)

    save_comparison(results)

    print()
    print("=" * 70)
    print("ALL MODEL EVALUATIONS COMPLETED")
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
