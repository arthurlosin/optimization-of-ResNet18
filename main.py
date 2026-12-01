import os
import json
import random
import warnings

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from config import Config
from dataset import TinyImageNet10Dataset
from model import BasicBlock, ResNetCustom
from learning import train_model

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from visualization import plot_history, plot_summary, print_summary_table, get_record

# Отключаем лишние предупреждения от sklearn и torchvision
warnings.filterwarnings("ignore", category=UserWarning)

# Фиксируем сиды для воспроизводимости
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


def _history_path(save_name: str) -> str:
    """Путь к файлу истории обучения, соответствующий имени чекпоинта."""
    return os.path.join(Config.SAVE_DIR, os.path.splitext(save_name)[0] + '_history.json')


def load_history(save_name: str):
    """Загружает историю обучения из JSON. Возвращает None, если файла нет."""
    path = _history_path(save_name)
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_or_train(model, train_loader, val_loader, epochs, lr, device, save_name: str):
    """
    Если в SAVE_DIR есть и чекпоинт, и история обучения — загружает их
    и возвращает историю без обучения.
    Иначе — обучает модель с нуля (train_model сам сохранит чекпоинт и историю).

    Флаг Config.RETRAIN = True принудительно запускает обучение.
    """
    ckpt_path = os.path.join(Config.SAVE_DIR, save_name)
    hist_path = _history_path(save_name)

    model = model.to(device)

    if not Config.RETRAIN and os.path.exists(ckpt_path) and os.path.exists(hist_path):
        try:
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            with open(hist_path, 'r', encoding='utf-8') as f:
                history = json.load(f)
            print(f"  Загружено из кэша: {ckpt_path}")
            return history
        except (RuntimeError, json.JSONDecodeError) as e:
            print(f"  Не удалось загрузить кэш ({e}) по причине переобучения")

    print(f"  Обучение с нуля: {save_name}")
    return train_model(model, train_loader, val_loader,
                       epochs, lr, device, save_name)


def prepare_data():
    """Подготовка данных: трансформации, датасеты и загрузчики (общая часть)."""
    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = TinyImageNet10Dataset(Config.ROOT_DIR, split='train', transform=train_transform)
    val_dataset = TinyImageNet10Dataset(Config.ROOT_DIR, split='val', transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE,
                              shuffle=True, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE,
                            shuffle=False, num_workers=Config.NUM_WORKERS)

    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    return train_loader, val_loader, train_dataset, val_dataset


def basic(train_loader, val_loader):
    print("\nОбучение базовой модели")
    base_model = ResNetCustom(BasicBlock, Config.BASE_LAYERS,
                              num_classes=Config.NUM_CLASSES,
                              channels=Config.BASE_CHANNELS)
    total_params = sum(p.numel() for p in base_model.parameters())
    print(f"Параметров в базовой модели: {total_params / 1e6:.2f}M")

    history_base = load_or_train(base_model, train_loader, val_loader,
                                 Config.EPOCHS, Config.LR, Config.DEVICE, "baseline.pth")

    plot_history(history_base, "Базовая модель")
    print(base_model)
    return history_base, base_model


def test_1(train_loader, val_loader):
    print("\nТест 3.1: Эксперименты с каналами")
    model_three_layers = ResNetCustom(BasicBlock, Config.BASE_LAYERS, Config.NUM_CLASSES,
                                      channels=Config.CHANNELS_B)

    history_three_layers = load_or_train(model_three_layers, train_loader, val_loader,
                                         Config.EPOCHS, Config.LR, Config.DEVICE, "3_1_B.pth")

    plot_history(history_three_layers, "3.1-B (64-128-256)")

    return history_three_layers, model_three_layers


def test_2(train_loader, val_loader):
    print("\nТест 3.2: Эксперименты с каналами")
    model_one_block = ResNetCustom(BasicBlock, Config.LAYERS_A, Config.NUM_CLASSES,
                                   channels=Config.BASE_CHANNELS)
    model_three_blocks = ResNetCustom(BasicBlock, Config.LAYERS_C, Config.NUM_CLASSES,
                                      channels=Config.BASE_CHANNELS)

    history_one_block = load_or_train(model_one_block, train_loader, val_loader,
                                      Config.EPOCHS, Config.LR, Config.DEVICE, "3_2_A.pth")
    history_three_blocks = load_or_train(model_three_blocks, train_loader, val_loader,
                                         Config.EPOCHS, Config.LR, Config.DEVICE, "3_2_B.pth")

    plot_history(history_one_block, "3.2-A ([1] x 4)")
    plot_history(history_three_blocks, "3.2-C ([3] x 4)")

    return (history_one_block, history_three_blocks,
            model_one_block, model_three_blocks)


def test_3(train_loader, val_loader):
    print("\nТест 3.3: Эксперименты с активацией")
    model_leaky_relu = ResNetCustom(BasicBlock, Config.BASE_LAYERS, Config.NUM_CLASSES,
                                    channels=Config.BASE_CHANNELS, activation=nn.LeakyReLU)
    model_elu = ResNetCustom(BasicBlock, Config.BASE_LAYERS, Config.NUM_CLASSES,
                             channels=Config.BASE_CHANNELS, activation=nn.ELU)
    model_gelu = ResNetCustom(BasicBlock, Config.BASE_LAYERS, Config.NUM_CLASSES,
                              channels=Config.BASE_CHANNELS, activation=nn.GELU)

    history_leaky_relu = load_or_train(model_leaky_relu, train_loader, val_loader,
                                       Config.EPOCHS, Config.LR, Config.DEVICE, "leaky_relu.pth")
    history_elu = load_or_train(model_elu, train_loader, val_loader,
                                Config.EPOCHS, Config.LR, Config.DEVICE, "elu.pth")
    history_gelu = load_or_train(model_gelu, train_loader, val_loader,
                                 Config.EPOCHS, Config.LR, Config.DEVICE, "gelu.pth")

    plot_history(history_leaky_relu, "3.3-B (LeakyReLU)")
    plot_history(history_elu, "3.3-C (ELU)")
    plot_history(history_gelu, "3.3-D (GELU)")

    return (history_leaky_relu, history_elu, history_gelu,
            model_leaky_relu, model_elu, model_gelu)


def final_test(val_loader, parameters):
    print("\nФинальный тест: Обучение финальной модели с аугментациями")

    train_transform_aug = transforms.Compose([
        transforms.Resize((72, 72)),
        transforms.RandomResizedCrop(64, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset_aug = TinyImageNet10Dataset(Config.ROOT_DIR, split='train',
                                              transform=train_transform_aug)
    train_loader_aug = DataLoader(train_dataset_aug, batch_size=Config.BATCH_SIZE,
                                  shuffle=True, num_workers=Config.NUM_WORKERS)

    final_model = ResNetCustom(BasicBlock, parameters['layers'][0], num_classes=Config.NUM_CLASSES,
                               channels=parameters['channels'][0], activation=parameters['act_func'][0])

    history_final = load_or_train(final_model, train_loader_aug, val_loader,
                                  Config.EPOCHS, Config.LR, Config.DEVICE, "final_model.pth")
    plot_history(history_final, "Финальная модель")
    return history_final, final_model


def model_analysis(final_model, val_loader, val_dataset, train_dataset):
    print("\nОценка финальной модели")

    best_model_path = os.path.join(Config.SAVE_DIR, "final_model.pth")
    if os.path.exists(best_model_path):
        final_model.load_state_dict(torch.load(best_model_path, map_location=Config.DEVICE))
    final_model.eval()

    # --- 4.2 Отчёт и матрица ошибок ---
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(Config.DEVICE)
            outputs = final_model(images)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    class_names = list(train_dataset.class_to_idx.keys())

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, cmap='Blues', xticks_rotation='vertical')
    plt.title("Confusion Matrix - Final Model")
    plt.show()

    # --- 4.3 Визуальный анализ ---
    print("\nВизуализация 10 предсказаний:")
    random_indices = np.random.choice(len(val_dataset), 10, replace=False)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.ravel()

    inv_normalize = transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225]
    )

    for i, idx in enumerate(random_indices):
        img, true_label = val_dataset[idx]
        img_tensor = img.unsqueeze(0).to(Config.DEVICE)

        with torch.no_grad():
            output = final_model(img_tensor)
            _, pred_label = output.max(1)
            pred_label = pred_label.item()

        img_show = inv_normalize(img).permute(1, 2, 0).numpy().clip(0, 1)

        axes[i].imshow(img_show)
        color = 'green' if true_label == pred_label else 'red'
        axes[i].set_title(f"True: {class_names[true_label]}\nPred: {class_names[pred_label]}",
                          color=color)
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()


def main():
    if not os.path.exists(Config.SAVE_DIR):
        os.makedirs(Config.SAVE_DIR)

    print(f"Используем устройство: {Config.DEVICE}")

    # --- Подготовка данных ---
    print("Загрузка данных...")
    train_loader, val_loader, train_dataset, val_dataset = prepare_data()

    # --- Последовательный запуск тестов ---
    acc_baseline, model_baseline = basic(train_loader, val_loader)

    acc_3_1_B, model_3_1_B = test_1(train_loader, val_loader)

    acc_3_2_A, acc_3_2_C, model_3_2_A, model_3_2_C = test_2(train_loader, val_loader)
    acc_3_3_B, acc_3_3_C, acc_3_3_D, model_3_3_B, model_3_3_C, model_3_3_D = test_3(train_loader, val_loader)

    def max_acc(*options):
        return max(options, key=lambda p: p[0])[1]  # Возвращает наибольшее значение

    parameters = {
        'channels': max_acc(
            (np.mean(acc_baseline['val_acc'][-5:]), (Config.BASE_CHANNELS, '(32, 64, 128, 256)')),
            (np.mean(acc_3_1_B['val_acc'][-5:]), (Config.CHANNELS_B, '(64, 128, 256)')),
        ),
        'layers': max_acc(
            (np.mean(acc_baseline['val_acc'][-5:]), (Config.BASE_LAYERS, '[2] x 4')),
            (np.mean(acc_3_2_A['val_acc'][-5:]), (Config.LAYERS_A, '[1] x 4')),
            (np.mean(acc_3_2_C['val_acc'][-5:]), (Config.LAYERS_C, '[3] x 4')),
        ),
        'act_func': max_acc(
            (np.mean(acc_baseline['val_acc'][-5:]), (nn.ReLU, 'ReLU')),
            (np.mean(acc_3_3_B['val_acc'][-5:]), (nn.LeakyReLU, 'LeakyReLU')),
            (np.mean(acc_3_3_C['val_acc'][-5:]), (nn.ELU, 'ELU')),
            (np.mean(acc_3_3_D['val_acc'][-5:]), (nn.GELU, 'GELU')),
        ),
    }

    plot_summary(histories=[acc_baseline, acc_3_1_B],
                 names=['Точность 3.1-A', 'Точность 3.1-B'])
    plot_summary(histories=[acc_3_2_A, acc_baseline, acc_3_2_C],
                 names=['Точность 3.2-A', 'Точность 3.2-B', 'Точность 3.2-C'])
    plot_summary(histories=[acc_baseline, acc_3_3_B, acc_3_3_C, acc_3_3_D],
                 names=['Точность 3.3-A', 'Точность 3.3-B', 'Точность 3.3-C', 'Точность 3.3-D'])

    print(f"\nПараметры финальной модели: \n"
          f"    Канал - {parameters['channels'][1]}\n"
          f"    Слои - {parameters['layers'][1]}\n"
          f"    Функция активации - {parameters['act_func'][1]}\n\n")

    acc_final, final_model = final_test(val_loader, parameters)

    print("\nСбор данных для итоговой таблицы...")

    # Вспомогательная функция для извлечения метрик

    records = [
        get_record("Baseline", "32→64→128→256, [2,2,2,2]", model_baseline, acc_baseline),
        get_record("3.1-A", "32→64→128→256", model_baseline, acc_baseline),
        get_record("3.1-B", "64→128→256", model_3_1_B, acc_3_1_B),
        get_record("3.2-A", "[1,1,1,1] блоков", model_3_2_A, acc_3_2_A),
        get_record("3.2-B", "[2,2,2,2] блоков", model_baseline, acc_baseline),
        get_record("3.2-C", "[3,3,3,3] блоков", model_3_2_C, acc_3_2_C),
        get_record("3.3-A", "ReLU", model_baseline, acc_baseline),
        get_record("3.3-B", "LeakyReLU", model_3_3_B, acc_3_3_B),
        get_record("3.3-C", "ELU", model_3_3_C, acc_3_3_C),
        get_record("3.3-D", "GELU", model_3_3_D, acc_3_3_D),
        get_record("Final", f"{parameters['channels'][1]}, {parameters['layers'][1]}, {parameters['act_func'][1]}",
                   final_model, acc_final)
    ]

    csv_save_path = os.path.join(Config.SAVE_DIR, "experiments_summary.csv")
    print_summary_table(records, save_path=csv_save_path)

    model_analysis(final_model, val_loader, val_dataset, train_dataset)
    print("Готово!")


if __name__ == "__main__":
    main()
