import torch


class Config:
    # Пути
    ROOT_DIR = "data/tiny-imagenet-200"  # Укажите ваш путь к датасету
    SAVE_DIR = "checkpoints"

    # Глобальные параметры
    NUM_CLASSES = 10
    BATCH_SIZE = 64
    EPOCHS = 35
    LR = 0.001
    NUM_WORKERS = 2

    # Параметры архитектуры
    BASE_CHANNELS = (32, 64, 128, 256)  # Укладываемся в лимит < 5M параметров
    CHANNELS_B = (64, 128, 256)

    LAYERS_A = [1, 1, 1, 1]
    BASE_LAYERS = [2, 2, 2, 2]
    LAYERS_C = [3, 3, 3, 3]

    RETRAIN = False

    # Устройство
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
