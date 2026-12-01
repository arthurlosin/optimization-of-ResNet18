import os
from PIL import Image
from torch.utils.data import Dataset


class TinyImageNet10Dataset(Dataset):
    def __init__(self, root_dir, split='train', selected_classes=None, transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        # Читаем все классы
        with open(os.path.join(root_dir, 'wnids.txt'), 'r') as f:
            all_classes = [line.strip() for line in f.readlines()]

        if selected_classes is None:
            selected_classes = all_classes[:10]

        self.class_to_idx = {cls: i for i, cls in enumerate(selected_classes)}
        self.samples = []

        if split == 'train':
            train_dir = os.path.join(root_dir, 'train')
            for cls in selected_classes:
                img_dir = os.path.join(train_dir, cls, 'images')
                if not os.path.exists(img_dir):
                    continue
                for img_name in os.listdir(img_dir):
                    img_path = os.path.join(img_dir, img_name)
                    label = self.class_to_idx[cls]
                    self.samples.append((img_path, label))

        elif split == 'val':
            val_dir = os.path.join(root_dir, 'val', 'images')
            anno_path = os.path.join(root_dir, 'val', 'val_annotations.txt')

            label_map = {}
            with open(anno_path, 'r') as f:
                for line in f:
                    img_name, cls, *_ = line.strip().split('\t')
                    if cls in self.class_to_idx:
                        label_map[img_name] = self.class_to_idx[cls]

            for img_name, label in label_map.items():
                img_path = os.path.join(val_dir, img_name)
                self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label
