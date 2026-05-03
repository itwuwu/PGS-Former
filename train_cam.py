import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.nn.functional as F
import torch.nn as nn
import cv2
import numpy as np
from torch.cuda.amp import autocast, GradScaler

from models.hybrid_net import HybridWSSSNet
from utils.dataset import WeaklySupervisedDataset

# === 配置 ===
BATCH_SIZE = 8  # 显存够的话开大
IMG_SIZE = 512
LR = 1e-4
EPOCHS = 20  # 建议多跑几轮，20-30
NUM_CLASSES = 6
GRAD_ACC_STEPS = 2  # 增加累积步数，因为 SEAM 比较吃显存
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def visualize_cam(img_tensor, cam_tensor, epoch, batch_idx, save_dir="vis_results"):
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    img = (np.clip(std * img + mean, 0, 1) * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    cam = cam_tensor[0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-7)
    cam = (cam * 255).astype(np.uint8)
    cam = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
    result = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
    cv2.imwrite(f"{save_dir}/epoch_{epoch}_{batch_idx}.jpg", result)


def train():
    print(f"🚀 开始 Pro Max 版训练: SEAM + FFT + Affinity")

    # ⚠️注意：SEAM 需要在训练循环里手动做数据增强，所以这里只做 resize 和 normalize
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 务必使用清洗后的数据！
    dataset = WeaklySupervisedDataset("", './data/train_loveda_clean.txt', transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)

    model = HybridWSSSNet(num_classes=NUM_CLASSES).to(DEVICE)

    # 学习率策略
    optimizer = optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': LR},
        {'params': model.fft_block.parameters(), 'lr': LR * 10},
        {'params': model.cmim.parameters(), 'lr': LR * 10},
        {'params': model.pcm.parameters(), 'lr': LR * 10},
        {'params': model.head.parameters(), 'lr': LR * 10},
    ], weight_decay=1e-4)

    criterion_cls = nn.MultiLabelSoftMarginLoss()
    scaler = GradScaler()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        optimizer.zero_grad()

        for i, (images, labels) in enumerate(dataloader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            with autocast():
                # 1. 原始前向传播
                out = model(images)
                loss_cls = criterion_cls(out['logits'], labels)

                # 2. SEAM 等变性约束 (核心魔法)
                # 生成一个缩小图 (Scale Augmentation)
                images_small = F.interpolate(images, scale_factor=0.5, mode='bilinear')
                out_small = model(images_small)

                # 获取 CAM
                cam_large = out['cams']  # [B, C, H/32, W/32]
                cam_small = out_small['cams']  # [B, C, H/64, W/64]

                # 把大图的 CAM 缩小，应该等于 小图的 CAM
                cam_large_down = F.interpolate(cam_large, scale_factor=0.5, mode='bilinear')

                # 计算一致性 Loss (Equivariance Loss)
                # 使用 L1 Loss 约束两者接近
                loss_er = F.l1_loss(cam_large_down, cam_small.detach())

                # 3. 激活正则化 (防止全图激活)
                loss_reg = torch.mean(cam_large) * 0.1

                # 总 Loss
                loss = loss_cls + loss_er + loss_reg
                loss = loss / GRAD_ACC_STEPS

            scaler.scale(loss).backward()

            if (i + 1) % GRAD_ACC_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            total_loss += loss.item() * GRAD_ACC_STEPS

            if i % 50 == 0:
                # 可视化第2类(Building) 或 第3类(Road)
                try:
                    visualize_cam(images[0], out['cams'][2][0], epoch, i)
                except:
                    pass
                print(
                    f"Ep[{epoch + 1}] St[{i}] Loss={loss.item() * GRAD_ACC_STEPS:.4f} (Cls:{loss_cls.item():.3f} ER:{loss_er.item():.3f})")

        print(f"Epoch {epoch + 1} Avg Loss: {total_loss / len(dataloader):.4f}")

        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"checkpoints/hybrid_wsss_epoch_{epoch + 1}.pth")


if __name__ == '__main__':
    train()