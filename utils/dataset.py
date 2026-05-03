import torch
from torch.utils.data import Dataset
from PIL import Image
import os


class WeaklySupervisedDataset(Dataset):
    def __init__(self, root_dir, list_path, transform=None):
        """
        :param root_dir: 图片文件夹路径
        :param list_path: txt文件路径，每一行格式：image_name.jpg 0 1 0 1 ...
        """
        self.root_dir = root_dir
        self.transform = transform
        self.items = []

        # 读取数据列表
        # 假设txt格式: filename class0_flag class1_flag ...
        if os.path.exists(list_path):
            with open(list_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    name = parts[0]
                    # 后面的数字转为 float 类型的标签向量
                    labels = [float(x) for x in parts[1:]]
                    self.items.append((name, labels))
        else:
            print(f"警告: 找不到 {list_path}，将使用伪造数据进行测试。")
            # 伪造一些数据用于跑通代码
            for i in range(10):
                self.items.append((f"dummy_{i}.jpg", [1.0, 0.0, 1.0] + [0.0] * 17))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        name, label = self.items[idx]

        # 尝试读取图片，读不到就生成随机图 (为了测试方便)
        img_path = os.path.join(self.root_dir, name)
        if os.path.exists(img_path):
            image = Image.open(img_path).convert('RGB')
        else:
            image = Image.new('RGB', (512, 512))  # 纯黑图代替

        label = torch.tensor(label, dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, label