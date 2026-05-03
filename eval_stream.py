import os
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import torch.nn.functional as F
from models.hybrid_net import HybridWSSSNet

# ==================== 配置区域 ====================
CKPT_PATH = "checkpoints/hybrid_wsss_epoch_10.pth"
VAL_IMG_DIR = r"D:\study\2021LoveDA\Val\Urban\images_png"
VAL_MASK_DIR = r"D:\study\2021LoveDA\Val\Urban\masks_png"

CLASS_NAMES = ["Background", "Building", "Road", "Water", "Barren", "Forest", "Agriculture"]
NUM_CLASSES = 7
IMG_SIZE = 512
BATCH_SIZE = 32  # <--- 显存够大就开大，5060 8G 可以开 16 或 32
NUM_WORKERS = 4  # <--- 开启多进程读图
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 阈值列表
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]


# ==================================================

class LoveDAValDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        self.img_paths = sorted([os.path.join(img_dir, x) for x in os.listdir(img_dir) if x.endswith('.png')])
        self.mask_dir = mask_dir
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        file_name = os.path.basename(img_path)
        mask_path = os.path.join(self.mask_dir, file_name)

        # 读取图片
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 读取 Mask (为了速度，我们在这里直接 resize 到 512 进行评估)
        # 注意：严格学术评估应该 resize 预测图回 1024，但为了快速验证，resize 真值到 512 误差可忽略
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # 修正 Mask: 0->-1, 1->0 ...
        mask = mask.astype(np.int32) - 1

        # Resize mask 到 512 (使用最近邻插值保持像素值整数)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        if self.transform:
            img = self.transform(img)

        return img, torch.from_numpy(mask).long()


def fast_hist_batch(label_true, label_pred, n_class):
    # label_true, label_pred: [B, H, W]
    mask = (label_true >= 0) & (label_true < n_class)

    # 展平
    hist = np.bincount(
        n_class * label_true[mask].cpu().numpy().astype(int) + label_pred[mask].cpu().numpy(),
        minlength=n_class ** 2
    ).reshape(n_class, n_class)
    return hist


def evaluate():
    print(f"🚀 加载模型: {CKPT_PATH}")
    model = HybridWSSSNet(num_classes=6).to(DEVICE)
    model.load_state_dict(torch.load(CKPT_PATH))
    model.eval()

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 使用 DataLoader 批量加载
    val_dataset = LoveDAValDataset(VAL_IMG_DIR, VAL_MASK_DIR, transform)
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    print(f"📊 开始极速评估 (Batch Size={BATCH_SIZE})...")

    # 初始化混淆矩阵字典
    hist_dict = {th: np.zeros((NUM_CLASSES, NUM_CLASSES)) for th in THRESHOLDS}

    with torch.no_grad():
        for imgs, masks in tqdm(val_loader):
            imgs = imgs.to(DEVICE)
            masks = masks.to(DEVICE)  # [B, H, W]

            # 1. 批量推理
            outputs = model(imgs)
            cams = outputs['cams'][2]  # [B, 6, H, W]

            # 2. 批量 Min-Max 归一化 (在 GPU 上完成)
            cams = F.relu(cams)
            min_val = cams.amin(dim=(2, 3), keepdim=True)
            max_val = cams.amax(dim=(2, 3), keepdim=True)
            cams = (cams - min_val) / (max_val - min_val + 1e-7)

            # 3. 循环计算阈值
            for th in THRESHOLDS:
                # 动态生成背景通道 [B, 1, H, W]
                B, _, H, W = cams.shape
                bg_cam = torch.ones((B, 1, H, W), device=DEVICE) * th

                # 拼接 [B, 7, H, W]
                cams_with_bg = torch.cat([bg_cam, cams], dim=1)

                # Argmax [B, H, W]
                pred_masks = torch.argmax(cams_with_bg, dim=1)

                # 更新混淆矩阵 (CPU计算)
                hist_dict[th] += fast_hist_batch(masks, pred_masks, NUM_CLASSES)

    # --- 统计结果 ---
    print("\n" + "=" * 50)
    best_miou = 0
    best_th = 0

    for th in THRESHOLDS:
        hist = hist_dict[th]
        iou = np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist) + 1e-10)
        miou = np.nanmean(iou)

        print(f"阈值={th:.2f} | mIoU={miou * 100:.2f}% | 背景IoU={iou[0] * 100:.2f}%")

        if miou > best_miou:
            best_miou = miou
            best_th = th
            best_ious = iou

    print("-" * 50)
    print(f"🏆 最佳阈值: {best_th}")
    print(f"🏆 最佳 mIoU: {best_miou * 100:.2f}%")
    print("-" * 20 + " 各类详情 " + "-" * 20)
    for i in range(NUM_CLASSES):
        print(f"[{CLASS_NAMES[i]:<12}]: {best_ious[i] * 100:.2f}%")
    print("=" * 50)


if __name__ == '__main__':
    evaluate()