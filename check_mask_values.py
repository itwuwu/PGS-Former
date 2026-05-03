import cv2
import numpy as np
import glob
import os

# 改成你的验证集 Mask 路径
MASK_DIR = r"D:\study\2021LoveDA\Val\Urban\masks_png"


def check():
    masks = glob.glob(os.path.join(MASK_DIR, "*.png"))
    if len(masks) == 0:
        print("没找到图片！")
        return

    print(f"正在检查 {len(masks)} 张掩膜的像素值...")

    # 随机抽 10 张检查
    unique_pixel_values = set()
    for i in range(min(10, len(masks))):
        path = masks[i]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        vals = np.unique(img)
        unique_pixel_values.update(vals)
        print(f"图片 {os.path.basename(path)} 包含像素值: {vals}")

    print("-" * 20)
    print(f"【最终结论】验证集包含的所有类别ID: {sorted(list(unique_pixel_values))}")


if __name__ == '__main__':
    check()