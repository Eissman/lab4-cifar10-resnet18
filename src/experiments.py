
"""
Лабораторная работа №4.
Сравнительный анализ экспериментов ResNet-18.

Построение итоговых графиков и визуализация
результатов классификации CIFAR-10.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from torchvision.datasets import CIFAR10

from src.config import (
    DATA_DIR,
    RESULTS_DIR,
    CLASS_NAMES,
    NUM_CLASSES,
    TEST_SIZE,
    EPOCHS,
    SEED,
    create_directories,
)

from src.visualization import (
    save_figure,
    validate_visualizations,
)


# ============================================================
# 1. Настройки оформления
# ============================================================

BASELINE_COLOR = "#2563EB"
AUGMENTED_COLOR = "#16A34A"

COLORS = {
    "baseline": BASELINE_COLOR,
    "augmented": AUGMENTED_COLOR,
}

NAMES = {
    "baseline": "Without augmentation",
    "augmented": "With augmentation",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


# ============================================================
# 2. Загрузка сохранённых результатов
# ============================================================

def load_results():
    """Загрузка CSV-файлов обоих экспериментов."""

    histories = {}
    matrices = {}
    class_metrics = {}
    predictions = {}

    for experiment in ("baseline", "augmented"):

        histories[experiment] = pd.read_csv(
            RESULTS_DIR
            / f"{experiment}_history.csv"
        )

        matrices[experiment] = pd.read_csv(
            RESULTS_DIR
            / f"{experiment}_confusion_matrix.csv",
            index_col=0,
        )

        class_metrics[experiment] = pd.read_csv(
            RESULTS_DIR
            / f"{experiment}_class_metrics.csv"
        )

        predictions[experiment] = pd.read_csv(
            RESULTS_DIR
            / f"{experiment}_predictions.csv"
        )

    summary = pd.read_csv(
        RESULTS_DIR / "test_comparison.csv"
    ).set_index("experiment")

    return (
        histories,
        matrices,
        class_metrics,
        predictions,
        summary,
    )


# ============================================================
# 3. Проверка согласованности результатов
# ============================================================

def validate_results(
    histories,
    matrices,
    class_metrics,
    predictions,
    summary,
):

    assert set(summary.index) == {
        "baseline",
        "augmented",
    }

    assert len(summary) == 2

    for experiment in ("baseline", "augmented"):

        history = histories[experiment]
        matrix = matrices[experiment]
        metrics = class_metrics[experiment]
        pred = predictions[experiment]

        assert len(history) == EPOCHS

        assert history["epoch"].tolist() == list(
            range(1, EPOCHS + 1)
        )

        assert matrix.shape == (
            NUM_CLASSES,
            NUM_CLASSES,
        )

        assert list(matrix.index) == list(CLASS_NAMES)
        assert list(matrix.columns) == list(CLASS_NAMES)

        assert matrix.to_numpy().sum() == TEST_SIZE

        assert len(pred) == TEST_SIZE

        assert np.array_equal(
            pred["image_index"].to_numpy(),
            np.arange(TEST_SIZE),
        )

        assert metrics["class"].tolist() == list(
            CLASS_NAMES
        )

        assert metrics["support"].sum() == TEST_SIZE

        actual = pred["actual_label"].to_numpy()
        predicted = pred["predicted_label"].to_numpy()

        assert np.all(
            (actual >= 0)
            & (actual < NUM_CLASSES)
        )

        assert np.all(
            (predicted >= 0)
            & (predicted < NUM_CLASSES)
        )

        reconstructed = np.zeros(
            (NUM_CLASSES, NUM_CLASSES),
            dtype=int,
        )

        np.add.at(
            reconstructed,
            (actual, predicted),
            1,
        )

        assert np.array_equal(
            reconstructed,
            matrix.to_numpy(),
        )

        accuracy = np.mean(
            actual == predicted
        ) * 100

        assert np.isclose(
            accuracy,
            summary.loc[
                experiment,
                "test_accuracy",
            ],
        )

        assert np.isclose(
            history["val_accuracy"].max(),
            summary.loc[
                experiment,
                "best_val_accuracy",
            ],
        )

        print(
            f"{experiment.upper()} "
            f"RESULTS VALIDATION: OK"
        )

    assert np.array_equal(
        predictions["baseline"]["actual_label"],
        predictions["augmented"]["actual_label"],
    )

    print("PAIRED TEST DATA VALIDATION: OK")
    print("ALL EXPERIMENT RESULTS VERIFIED")


# ============================================================
# 4. Графики обучения
# ============================================================

def plot_training_comparison(histories):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 9),
    )

    plots = [
        (
            "train_accuracy",
            "Training Accuracy",
            "Accuracy (%)",
        ),
        (
            "val_accuracy",
            "Validation Accuracy",
            "Accuracy (%)",
        ),
        (
            "train_loss",
            "Training Loss",
            "Loss",
        ),
        (
            "val_loss",
            "Validation Loss",
            "Loss",
        ),
    ]

    for ax, (column, title, ylabel) in zip(
        axes.flat,
        plots,
    ):

        for experiment, history in histories.items():

            ax.plot(
                history["epoch"],
                history[column],
                color=COLORS[experiment],
                linewidth=2,
                label=NAMES[experiment],
            )

        ax.set_title(
            title,
            fontweight="bold",
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)

        ax.grid(alpha=0.25)

        ax.legend(
            frameon=False,
            fontsize=9,
        )

        ax.set_xlim(1, EPOCHS)

        if "accuracy" in column:
            ax.set_ylim(0, 105)
        else:
            ax.set_ylim(bottom=0)

    fig.suptitle(
        "ResNet-18: Training Comparison",
        fontsize=19,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.95)
    )

    return save_figure(
        fig,
        "training_comparison.png",
    )


# ============================================================
# 5. Сравнение итоговых метрик
# ============================================================

def plot_test_comparison(summary):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 6),
        gridspec_kw={
            "width_ratios": [2.2, 1, 1.2]
        },
    )

    metric_columns = [
        "test_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
    ]

    positions = np.arange(
        len(metric_columns)
    )

    width = 0.36

    ax = axes[0]

    for experiment, offset in (
        ("baseline", -width / 2),
        ("augmented", width / 2),
    ):

        values = summary.loc[
            experiment,
            metric_columns,
        ].to_numpy(dtype=float)

        bars = ax.bar(
            positions + offset,
            values,
            width=width,
            color=COLORS[experiment],
            label=NAMES[experiment],
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9,
        )

    ax.set_xticks(
        positions,
        metric_names,
    )

    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("Classification Metrics")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.2)

    # Сравнение функции потерь.

    ax = axes[1]

    bars = ax.bar(
        ["Baseline", "Augmented"],
        summary.loc[
            ["baseline", "augmented"],
            "test_loss",
        ],
        color=[
            BASELINE_COLOR,
            AUGMENTED_COLOR,
        ],
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4,
    )

    ax.set_title("Test Loss")
    ax.set_ylim(
        0,
        summary["test_loss"].max() * 1.2,
    )

    ax.grid(axis="y", alpha=0.2)

    # Сравнение количества ошибок.

    ax = axes[2]

    bars = ax.bar(
        ["Baseline", "Augmented"],
        summary.loc[
            ["baseline", "augmented"],
            "incorrect_predictions",
        ],
        color=[
            BASELINE_COLOR,
            AUGMENTED_COLOR,
        ],
    )

    ax.bar_label(
        bars,
        fmt="%.0f",
        padding=4,
    )

    ax.set_title("Incorrect Predictions")
    ax.set_ylabel("Number of images")

    ax.set_ylim(
        0,
        summary[
            "incorrect_predictions"
        ].max() * 1.2,
    )

    ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "CIFAR-10: Independent Test Results",
        fontsize=19,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.94)
    )

    return save_figure(
        fig,
        "test_comparison.png",
    )


# ============================================================
# 6. Матрицы ошибок
# ============================================================

def plot_confusion_matrices(matrices, summary):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(17, 8),
    )

    for ax, experiment in zip(
        axes,
        ("baseline", "augmented"),
    ):

        matrix = matrices[experiment]

        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            vmin=0,
            vmax=1000,
            square=True,
            linewidths=0.4,
            annot_kws={"size": 9},
            cbar=False,
            ax=ax,
        )

        accuracy = summary.loc[
            experiment,
            "test_accuracy",
        ]

        ax.set_title(
            f"{NAMES[experiment]}\n"
            f"Accuracy: {accuracy:.2f}%",
            fontweight="bold",
        )

        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")

        ax.tick_params(
            axis="x",
            rotation=45,
        )

        ax.tick_params(
            axis="y",
            rotation=0,
        )

    fig.suptitle(
        "ResNet-18: Confusion Matrices",
        fontsize=19,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.94)
    )

    return save_figure(
        fig,
        "confusion_matrices.png",
    )


# ============================================================
# 7. Сравнение метрик каждого класса
# ============================================================

def plot_class_metrics(class_metrics):

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 13),
    )

    positions = np.arange(NUM_CLASSES)
    width = 0.36

    columns = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-score"),
    ]

    for ax, (column, title) in zip(
        axes,
        columns,
    ):

        for experiment, offset in (
            ("baseline", -width / 2),
            ("augmented", width / 2),
        ):

            values = class_metrics[
                experiment
            ][column].to_numpy()

            ax.bar(
                positions + offset,
                values,
                width=width,
                color=COLORS[experiment],
                label=NAMES[experiment],
            )

        ax.set_title(
            title,
            fontweight="bold",
        )

        ax.set_ylabel("Score (%)")

        ax.set_xticks(
            positions,
            CLASS_NAMES,
            rotation=20,
        )

        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, loc="lower right")

    fig.suptitle(
        "CIFAR-10: Per-Class Performance",
        fontsize=19,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.96)
    )

    return save_figure(
        fig,
        "class_metrics_comparison.png",
    )


# ============================================================
# 8. Реальные примеры предсказаний
# ============================================================

def plot_prediction_examples(predictions):

    dataset = CIFAR10(
        root=str(DATA_DIR),
        train=False,
        download=False,
        transform=None,
    )

    baseline = predictions["baseline"]
    augmented = predictions["augmented"]

    actual = baseline[
        "actual_label"
    ].to_numpy()

    assert np.array_equal(
        actual,
        np.asarray(dataset.targets),
    )

    baseline_pred = baseline[
        "predicted_label"
    ].to_numpy()

    augmented_pred = augmented[
        "predicted_label"
    ].to_numpy()

    baseline_correct = baseline_pred == actual
    augmented_correct = augmented_pred == actual

    groups = {
        "Both correct": (
            baseline_correct
            & augmented_correct
        ),

        "Corrected by augmentation": (
            ~baseline_correct
            & augmented_correct
        ),

        "Baseline only correct": (
            baseline_correct
            & ~augmented_correct
        ),

        "Both incorrect": (
            ~baseline_correct
            & ~augmented_correct
        ),
    }

    generator = np.random.default_rng(SEED)

    fig, axes = plt.subplots(
        4,
        2,
        figsize=(10, 15),
    )

    for row, (group_name, mask) in enumerate(
        groups.items()
    ):

        indices = np.flatnonzero(mask)

        chosen = generator.choice(
            indices,
            size=min(2, len(indices)),
            replace=False,
        )

        print(
            f"{group_name}: "
            f"{len(indices)} images"
        )

        for column in range(2):

            ax = axes[row, column]
            ax.axis("off")

            if column >= len(chosen):

                ax.set_title(
                    f"{group_name}\nNo sample"
                )

                continue

            index = int(chosen[column])

            image, label = dataset[index]

            ax.imshow(
                image,
                interpolation="nearest",
            )

            baseline_label = CLASS_NAMES[
                baseline_pred[index]
            ]

            augmented_label = CLASS_NAMES[
                augmented_pred[index]
            ]

            ax.set_title(
                f"{group_name}\n"
                f"Actual: {CLASS_NAMES[label]}",
                fontsize=11,
                fontweight="bold",
            )

            ax.text(
                0.5,
                -0.04,
                f"Baseline: {baseline_label}",
                transform=ax.transAxes,
                ha="center",
                va="top",
                color=(
                    "#16A34A"
                    if baseline_correct[index]
                    else "#DC2626"
                ),
                fontsize=11,
            )

            ax.text(
                0.5,
                -0.12,
                f"Augmented: {augmented_label}",
                transform=ax.transAxes,
                ha="center",
                va="top",
                color=(
                    "#16A34A"
                    if augmented_correct[index]
                    else "#DC2626"
                ),
                fontsize=11,
            )

    fig.suptitle(
        "CIFAR-10: Real Prediction Examples",
        fontsize=18,
        fontweight="bold",
    )

    fig.subplots_adjust(
        top=0.92,
        bottom=0.07,
        hspace=0.65,
        wspace=0.25,
    )

    return save_figure(
        fig,
        "prediction_examples.png",
    )


# ============================================================
# 9. Итоговый анализ результатов
# ============================================================

def print_final_analysis(summary):

    baseline = summary.loc["baseline"]
    augmented = summary.loc["augmented"]

    accuracy_gain = (
        augmented["test_accuracy"]
        - baseline["test_accuracy"]
    )

    errors_reduced = (
        baseline["incorrect_predictions"]
        - augmented["incorrect_predictions"]
    )

    error_reduction = (
        errors_reduced
        / baseline["incorrect_predictions"]
        * 100
    )

    loss_reduction = (
        1
        - augmented["test_loss"]
        / baseline["test_loss"]
    ) * 100

    print()
    print("=" * 70)
    print("FINAL EXPERIMENT ANALYSIS")
    print("=" * 70)

    print(
        f"Baseline test accuracy: "
        f"{baseline['test_accuracy']:.2f}%"
    )

    print(
        f"Augmented test accuracy: "
        f"{augmented['test_accuracy']:.2f}%"
    )

    print(
        f"Accuracy gain: "
        f"{accuracy_gain:+.2f} p.p."
    )

    print(
        f"Errors reduced: "
        f"{int(errors_reduced)}"
    )

    print(
        f"Relative error reduction: "
        f"{error_reduction:.2f}%"
    )

    print(
        f"Test loss reduction: "
        f"{loss_reduction:.2f}%"
    )

    print(
        f"Total training epochs: "
        f"{EPOCHS * 2}"
    )

    print("=" * 70)


# ============================================================
# 10. Основная функция
# ============================================================

def main():

    create_directories()

    print("=" * 70)
    print("CIFAR-10 COMPARATIVE EXPERIMENT ANALYSIS")
    print("=" * 70)

    (
        histories,
        matrices,
        class_metrics,
        predictions,
        summary,
    ) = load_results()

    validate_results(
        histories,
        matrices,
        class_metrics,
        predictions,
        summary,
    )

    paths = []

    print()
    print("[1/5] Generating training curves...")

    paths.append(
        plot_training_comparison(histories)
    )

    print()
    print("[2/5] Comparing test metrics...")

    paths.append(
        plot_test_comparison(summary)
    )

    print()
    print("[3/5] Generating confusion matrices...")

    paths.append(
        plot_confusion_matrices(
            matrices,
            summary,
        )
    )

    print()
    print("[4/5] Comparing per-class metrics...")

    paths.append(
        plot_class_metrics(class_metrics)
    )

    print()
    print("[5/5] Visualizing predictions...")

    paths.append(
        plot_prediction_examples(predictions)
    )

    validate_visualizations(paths)

    print_final_analysis(summary)

    print()
    print("ALL COMPARATIVE FIGURES GENERATED")
    print("EXPERIMENT ANALYSIS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
