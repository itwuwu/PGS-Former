import os
import torch
import cv2
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm  # 进度条库
from PIL import Image

from models.hybrid_net import HybridWSSSNet
from utils.dataset import WeaklySupervisedDataset

# === 配置 ===
# 1. 你的模型权重路径 (用你刚跑出来的第10轮权重)
CKPT_PATH = "checkpoints/hybrid_wsss_epoch_10.pth"
# 2. 数据列表
LIST_PATH = "./data/train_loveda.txt"
# 3. 结果保存路径 (生成的伪标签放这里)
SAVE_DIR = "./data/pseudo_masks"
# 4. 参数
NUM_CLASSES = 6  # LoveDA 前景类数
IMG_SIZE = 512
BATCH_SIZE = 8
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# LoveDA 调色板 (用于可视化保存，方便肉眼检查)
# 格式: [R, G, B] -> 0:背景(黑), 1:建筑(红), 2:路(黄), ...
PALETTE = [
    0, 0, 0,  # Background
    255, 0, 0,  # Building
    255, 255, 0,  # Road
    0, 0, 255,  # Water
    128, 128, 128,  # Barren
    0, 128, 0,  # Forest
    0, 255, 0  # Agriculture
]


def generate():
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)
        os.makedirs(os.path.join(SAVE_DIR, "viz"))  # 存一份可视化的图给自己看

    print(f"正在加载模型: {CKPT_PATH}")
    model = HybridWSSSNet(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(CKPT_PATH))
    model.eval()

    # 数据准备
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 这里我们稍作修改，让Dataset返回文件名，方便保存
    # 临时定义一个简单的Dataset读取逻辑
    with open(LIST_PATH, 'r') as f:
        lines = f.readlines()

    print(f"共需生成 {len(lines)} 张掩膜...")

    for i, line in enumerate(tqdm(lines)):
        parts = line.strip().split()
        img_path = parts[0]

        # 1. 读取图片
        if not os.path.exists(img_path): continue
        name = os.path.basename(img_path).replace(".jpg", ".png").replace(".png", ".png")

        img = Image.open(img_path).convert("RGB")
        w_orig, h_orig = img.size  # 记录原始尺寸

        # 2. 预处理
        input_tensor = transform(img).unsqueeze(0).to(DEVICE)

        # 3. 推理
        with torch.no_grad():
            outputs = model(input_tensor)
            # 取融合后的 CAM [1, C, H, W]
            cams = outputs['cams'][2]

            # 上采样回原始尺寸 (非常重要！掩膜必须和原图一样大)
            cams = torch.nn.functional.interpolate(cams, size=(h_orig, w_orig), mode='bilinear', align_corners=False)
            cams = cams[0].cpu().numpy()  # [C, H, W]

        # 4. 生成 Mask (核心逻辑)
        # 策略：Hard Threshold + Argmax

        # 设置背景阈值 (超参数，通常 0.2 - 0.3)
        # 如果某个像素所有类别的激活值都小于 0.25，就认为是背景
        bg_score = 0.25
        bg_cam = np.ones((1, h_orig, w_orig)) * bg_score

        # 拼接: [Background, Class1, Class2 ...]
        cams_with_bg = np.concatenate([bg_cam, cams], axis=0)

        # Argmax: 找出最大值的索引 -> 0是背景，1是建筑，2是路...
        # 这就是我们要的伪标签！
        pred_mask = np.argmax(cams_with_bg, axis=0).astype(np.uint8)

        # 5. 保存结果

        # A. 保存用于训练的灰度图 (像素值是 0,1,2...)
        # 这张图肉眼看是全黑的，但在电脑里是对的
        mask_save_path = os.path.join(SAVE_DIR, name)
        cv2.imwrite(mask_save_path, pred_mask)

        # B. 保存用于肉眼检查的彩色图 (可视化)
        if i % 50 == 0:  # 每50张存一张彩色的看看
            viz_mask = Image.fromarray(pred_mask)
            viz_mask.putpalette(PALETTE)
            viz_mask.save(os.path.join(SAVE_DIR, "viz", name))

    print("全部生成完毕！")
    print(f"训练用掩膜保存在: {SAVE_DIR}")
    print(f"可视化检查保存在: {SAVE_DIR}/viz")


if __name__ == '__main__':
    generate()