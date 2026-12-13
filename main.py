
"""
Лабораторная работа №4.

Дисциплина:
Современные методы разработки ИИ-решений.

Тема:
Создание CNN для классификации изображений.

Единая точка запуска проекта CIFAR10_ResNet18.
"""

import argparse
import csv
import subprocess
import sys
import time

from src.config import (
    ROOT_DIR,
    RESULTS_DIR,
    EXPERIMENTS,
    EPOCHS,
    create_directories,
)


# ============================================================
# 1. Запуск программных модулей
# ============================================================

def run_module(title, module, *arguments):

    print()
    print("=" * 75, flush=True)
    print(title, flush=True)
    print("=" * 75, flush=True)

    command = [
        sys.executable,
        "-m",
        module,
        *arguments,
    ]

    subprocess.run(
        command,
        cwd=ROOT_DIR,
        check=True,
    )

    print(
        f"STAGE COMPLETED: {title}",
        flush=True,
    )


# ============================================================
# 2. Проверка сохранённых моделей
# ============================================================

def check_checkpoints(required=False):

    available = 0

    print()
    print("MODEL CHECKPOINTS:")

    for experiment, settings in EXPERIMENTS.items():

        path = settings["checkpoint"]

        if path.exists():

            available += 1

            size = (
                path.stat().st_size / 1024**2
            )

            print(
                f"{path.name}: "
                f"{size:.2f} MiB - FOUND"
            )

        else:

            print(f"{path.name}: NOT FOUND")

            if required:

                raise FileNotFoundError(
                    f"Required checkpoint: {path}"
                )

    return available


# ============================================================
# 3. Вывод итоговых результатов
# ============================================================

def print_final_results():

    summary_path = (
        RESULTS_DIR / "test_comparison.csv"
    )

    with summary_path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        rows = {
            row["experiment"]: row
            for row in csv.DictReader(file)
        }

    baseline = rows["baseline"]
    augmented = rows["augmented"]

    baseline_accuracy = float(
        baseline["test_accuracy"]
    )

    augmented_accuracy = float(
        augmented["test_accuracy"]
    )

    gain = (
        augmented_accuracy
        - baseline_accuracy
    )

    baseline_errors = int(
        baseline["incorrect_predictions"]
    )

    augmented_errors = int(
        augmented["incorrect_predictions"]
    )

    print()
    print("=" * 75)
    print("FINAL LABORATORY WORK RESULTS")
    print("=" * 75)

    print("Dataset: CIFAR-10")
    print("Architecture: ResNet-18")

    print(
        f"Training epochs per model: {EPOCHS}"
    )

    print(
        f"Total recorded training epochs: "
        f"{EPOCHS * len(EXPERIMENTS)}"
    )

    print("-" * 75)

    print(
        f"Baseline test accuracy: "
        f"{baseline_accuracy:.2f}%"
    )

    print(
        f"Augmented test accuracy: "
        f"{augmented_accuracy:.2f}%"
    )

    print(
        f"Accuracy gain: {gain:+.2f} p.p."
    )

    print(
        f"Baseline errors: {baseline_errors}"
    )

    print(
        f"Augmented errors: {augmented_errors}"
    )

    print(
        f"Errors reduced: "
        f"{baseline_errors - augmented_errors}"
    )

    print("-" * 75)

    print(
        f"PNG figures: "
        f"{len(list(RESULTS_DIR.glob('*.png')))}"
    )

    print(
        f"CSV files: "
        f"{len(list(RESULTS_DIR.glob('*.csv')))}"
    )

    print(f"Results directory: {RESULTS_DIR}")

    print("=" * 75)


# ============================================================
# 4. Основная функция
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Laboratory work No. 4: "
            "CIFAR-10 and ResNet-18"
        )
    )

    parser.add_argument(
        "--evaluate",
        action="store_true",
        help=(
            "Evaluate saved models again "
            "without retraining."
        ),
    )

    args = parser.parse_args()

    create_directories()

    start_time = time.perf_counter()

    print("=" * 75)
    print("LABORATORY WORK No. 4")
    print("CNN IMAGE CLASSIFICATION")
    print("CIFAR-10 / RESNET-18")
    print("=" * 75)

    print(f"Project directory: {ROOT_DIR}")
    print(f"Python executable: {sys.executable}")

    print(
        "Mode: "
        + (
            "MODEL RE-EVALUATION"
            if args.evaluate
            else "SAVED RESULTS VERIFICATION"
        )
    )

    available = check_checkpoints(
        required=args.evaluate,
    )

    if available == 0:

        print()
        print(
            "Model weights are unavailable. "
            "Only saved results and source code "
            "will be checked."
        )

    completed_stages = 0

    # Проверка конфигурации.

    run_module(
        "CONFIGURATION",
        "src.config",
    )

    completed_stages += 1

    # Дополнительное тестирование моделей.
    # Повторного обучения здесь нет.

    if args.evaluate:

        run_module(
            "DATASET VISUALIZATION",
            "src.visualization",
        )

        completed_stages += 1

        run_module(
            "INDEPENDENT MODEL EVALUATION",
            "src.evaluate",
        )

        completed_stages += 1

        run_module(
            "COMPARATIVE EXPERIMENT ANALYSIS",
            "src.experiments",
        )

        completed_stages += 1

    # Автоматизированные тесты.

    run_module(
        "AUTOMATED TESTING",
        "pytest",
        "-v",
        "tests",
    )

    completed_stages += 1

    print_final_results()

    elapsed = (
        time.perf_counter() - start_time
    )

    print()
    print("=" * 75)
    print("ALL REQUESTED STAGES COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print(
        f"Completed stages: {completed_stages}"
    )

    print("Automated testing: PASSED")
    print("Model retraining: NOT PERFORMED")

    print(
        f"Total execution time: "
        f"{elapsed:.2f} seconds"
    )

    print("LABORATORY WORK VERIFICATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":

    try:

        main()

    except subprocess.CalledProcessError as error:

        print(
            f"EXECUTION FAILED: {error}",
            file=sys.stderr,
        )

        sys.exit(error.returncode)

    except Exception as error:

        print(
            f"ERROR: {error}",
            file=sys.stderr,
        )

        sys.exit(1)
