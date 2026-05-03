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
BATCH_SIZE = 16
NUM_WORKERS = 0  # Windows 调试建议先设为 0，稳定后再改 4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]


# ==================================================

def cv_imread(file_path):
    try:
        cv_img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), -1)
        return cv_img
    except Exception:
        return None


class LoveDAValDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        # 【修复1】过滤掉以 "._" 开头的垃圾文件
        self.img_paths = sorted([
            os.path.join(img_dir, x)
            for x in os.listdir(img_dir)
            if x.endswith('.png') and not x.startswith('._')
        ])
        self.mask_dir = mask_dir
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        file_name = os.path.basename(img_path)
        mask_path = os.path.join(self.mask_dir, file_name)

        # 读取图片
        img = cv_imread(img_path)
        if img is None:
            # 万一还有坏图，返回全黑图防止崩溃
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 读取 Mask
        mask = cv_imread(mask_path)
        if mask is None:
            mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.int32) - 1
        else:
            if len(mask.shape) == 3: mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
            mask = mask.astype(np.int32) - 1
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        if self.transform:
            img = self.transform(img)

        return img, torch.from_numpy(mask).long()


def fast_hist_batch(label_true, label_pred, n_class):
    # label_true: [B, 512, 512], label_pred: [B, 512, 512]
    # 展平
    label_true = label_true.flatten()
    label_pred = label_pred.flatten()

    mask = (label_true >= 0) & (label_true < n_class)

    try:
        # 确保数据都在 CPU 上计算 bincount
        hist = np.bincount(
            n_class * label_true[mask].cpu().numpy().astype(int) + label_pred[mask].cpu().numpy(),
            minlength=n_class ** 2
        ).reshape(n_class, n_class)
    except ValueError:
        hist = np.zeros((n_class, n_class))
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

    val_dataset = LoveDAValDataset(VAL_IMG_DIR, VAL_MASK_DIR, transform)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    print(f"📊 开始极速评估 (Batch Size={BATCH_SIZE})...")
    hist_dict = {th: np.zeros((NUM_CLASSES, NUM_CLASSES)) for th in THRESHOLDS}

    with torch.no_grad():
        for imgs, masks in tqdm(val_loader):
            imgs = imgs.to(DEVICE)
            masks = masks.to(DEVICE)  # [B, 512, 512]

            outputs = model(imgs)
            cams = outputs['cams'][2]  # [B, 6, 16, 16] (尺寸很小)

            # 【修复2】关键！先把 CAM 放大回 512x512
            cams = F.interpolate(cams, size=(IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=False)

            # Min-Max 归一化
            cams = F.relu(cams)
            min_val = cams.amin(dim=(2, 3), keepdim=True)
            max_val = cams.amax(dim=(2, 3), keepdim=True)
            cams = (cams - min_val) / (max_val - min_val + 1e-7)

            for th in THRESHOLDS:
                B, _, H, W = cams.shape
                bg_cam = torch.ones((B, 1, H, W), device=DEVICE) * th
                cams_with_bg = torch.cat([bg_cam, cams], dim=1)

                # 现在的 pred_masks 也是 [B, 512, 512] 了，和 masks 匹配！
                pred_masks = torch.argmax(cams_with_bg, dim=1)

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