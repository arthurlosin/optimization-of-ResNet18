import csv
import matplotlib.pyplot as plt
import numpy as np


def plot_history(history, title="Model"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(history['train_loss'], label='Train Loss', color='blue')
    ax1.plot(history['val_loss'], label='Val Loss', color='red')
    ax1.set_title(title)
    ax1.set_xlabel('Число эпох')
    ax1.set_ylabel('Кросс-энтропийные потери')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history['train_acc'], label='Train Acc', color='blue')
    ax2.plot(history['val_acc'], label='Val Acc', color='red')
    ax2.set_title(title)
    ax2.set_xlabel('Число эпох')
    ax2.set_ylabel('Точность, %')
    ax2.legend()
    ax2.grid(True)
    plt.show()


def plot_summary(histories, names, title="Сравнение моделей"):
    """
    Строит две картинки:
    1. Сравнение train accuracy нескольких моделей.
    2. Сравнение validation accuracy нескольких моделей.
    """
    if len(histories) != len(names):
        raise ValueError("len(histories) должен совпадать с len(names)")

    fig1, ax1 = plt.subplots(figsize=(10, 5))
    for history, name in zip(histories, names):
        epochs = range(1, len(history["train_acc"]) + 1)
        ax1.plot(epochs, history["train_acc"], marker="o", label=name)
    ax1.set_title(f"{title}: Train Data")
    ax1.set_xlabel("Число эпох")
    ax1.set_ylabel("Точность, %")
    ax1.legend()
    ax1.grid(True)

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    for history, name in zip(histories, names):
        epochs = range(1, len(history["val_acc"]) + 1)
        ax2.plot(epochs, history["val_acc"], marker="o", label=name)
    ax2.set_title(f"{title}: Validation Data")
    ax2.set_xlabel("Число эпох")
    ax2.set_ylabel("Точность, %")
    ax2.legend()
    ax2.grid(True)

    plt.show()


def get_record(stage, config, model, history):
    # Считаем параметры
    params = sum(p.numel() for p in model.parameters())

    return {
        "stage": stage,
        "config": config,
        "params": params,
        "val_acc": np.mean(history['val_acc'][-5:]),
        "train_acc": np.mean(history['train_acc'][-5:])
    }


def print_summary_table(records, save_path=None):
    print("\nТаблица 4.4: Сводка экспериментов")

    fmt = "{:<10} | {:<60} | {:>10} | {:>9} | {:>10}"
    print(fmt.format("Этап", "Конфигурация", "Параметры", "Val Acc", "Train Acc"))
    print("-" * 115)

    for r in records:
        print(fmt.format(r["stage"], r["config"][:60], f"{r['params'] / 1e6:.2f}M",
                         f"{r['val_acc']:.2f}%", f"{r['train_acc']:.2f}%"))

    if save_path is not None:
        with open(save_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Этап", "Конфигурация", "Параметры",
                             "Val Accuracy", "Train Accuracy"])
            for r in records:
                writer.writerow([r["stage"], r["config"], f"{r['params'] / 1e6:.2f}M",
                                 f"{r['val_acc']:.2f}", f"{r['train_acc']:.2f}"])

        print(f"\nТаблица сохранена: {save_path}")
