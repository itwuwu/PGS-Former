import os
import glob
import cv2
import torch
import numpy as np
from PIL import Image
import torch.nn.functional as F
from torchvision import transforms
from models.hybrid_net import HybridWSSSNet

# === 配置 ===
CKPT_PATH = "checkpoints/hybrid_wsss_epoch_18.pth"
VAL_IMG_DIR = r"D:\study\2021LoveDA\Val\Urban\images_png"
VAL_MASK_DIR = r"D:\study\2021LoveDA\Val\Urban\masks_png"
SAVE_DIR = "debug_results"
NUM_IMAGES = 10  # 只看10张
IMG_SIZE = 512
DEVICE = 'cuda'

# LoveDA 调色板 (简单版)
COLORS = np.array([
    [0, 0, 0],  # Background: 黑
    [255, 0, 0],  # Building: 红
    [255, 255, 0],  # Road: 黄
    [0, 0, 255],  # Water: 蓝
    [128, 128, 128],  # Barren: 灰
    [0, 128, 0],  # Forest: 绿
    [0, 255, 0]  # Agriculture: 亮绿
], dtype=np.uint8)


def colorize_mask(mask):
    # mask: [H, W] (0~6)
    mask_color = COLORS[mask]
    return mask_color


def main():
    if not os.path.exists(SAVE_DIR): os.makedirs(SAVE_DIR)

    model = HybridWSSSNet(num_classes=6).to(DEVICE)
    model.load_state_dict(torch.load(CKPT_PATH))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    img_paths = glob.glob(os.path.join(VAL_IMG_DIR, "*.png"))[:NUM_IMAGES]

    print(f"正在生成 {NUM_IMAGES} 张对比图...")

    for img_path in img_paths:
        name = os.path.basename(img_path)

        # 1. 读图
        img_pil = Image.open(img_path).convert("RGB")
        w, h = img_pil.size
        input_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

        # 2. 推理
        with torch.no_grad():
            outputs = model(input_tensor)
            cams = outputs['cams'][2]  # [1, 6, H, W]
            cams = F.interpolate(cams, size=(h, w), mode='bilinear', align_corners=False)

            # Min-Max 归一化
            cams = F.relu(cams)
            min_v, max_v = cams.min(), cams.max()
            cams = (cams - min_v) / (max_v - min_v + 1e-7)

            # 生成预测 Mask (阈值 0.25)
            bg_score = 0.25
            bg_cam = torch.ones(1, 1, h, w).to(DEVICE) * bg_score
            cams_with_bg = torch.cat([bg_cam, cams], dim=1)
            pred_mask = torch.argmax(cams_with_bg, dim=1).squeeze().cpu().numpy().astype(np.uint8)

        # 3. 读真值
        mask_path = img_path.replace("images_png", "masks_png")
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        gt_mask = (gt_mask - 1).clip(0, 6).astype(np.uint8)  # 对齐

        # 4. 拼图 (原图 | 真值 | 预测)
        img_vis = np.array(img_pil)
        gt_vis = colorize_mask(gt_mask)
        pred_vis = colorize_mask(pred_mask)

        # 加上文字
        cv2.putText(gt_vis, "Ground Truth", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(pred_vis, "Prediction", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        combined = np.hstack([img_vis, gt_vis, pred_vis])
        cv2.imwrite(os.path.join(SAVE_DIR, name), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))

    print(f"完成！请打开 {SAVE_DIR} 查看结果。")


if __name__ == "__main__":
    main()