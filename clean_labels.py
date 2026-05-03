import os
import glob
import cv2
import numpy as np
from tqdm import tqdm

# === 配置 ===
DATA_ROOT = r"D:\study\2021LoveDA\Train"
SAVE_TXT = "data/train_loveda_clean.txt"

# 类别 ID: [2:建筑, 3:道路, 4:水体, 5:荒地, 6:森林, 7:农业]
CLASS_IDS = [2, 3, 4, 5, 6, 7]

# 【核心阈值】只有当该类别的像素数超过这个值，才打标为 1
# 512x512 = 262,144 像素。
# 500 像素大约占 0.2%，既能过滤噪点，又不会漏掉小房子
PIXEL_THRESHOLD = 500


def generate_clean_tags():
    search_pattern = os.path.join(DATA_ROOT, "*", "images_png", "*.png")
    img_files = glob.glob(search_pattern)

    print(f"找到 {len(img_files)} 张图片，开始清洗标签 (阈值: {PIXEL_THRESHOLD} 像素)...")

    lines = []
    dropped_tags = 0  # 统计一下我们扔掉了多少垃圾标签

    for img_path in tqdm(img_files):
        mask_path = img_path.replace("images_png", "masks_png")
        if not os.path.exists(mask_path):
            mask_path = mask_path.replace(".png", ".tif")
            if not os.path.exists(mask_path): continue

        # 读取 Mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None: continue

        vec = []
        for cid in CLASS_IDS:
            # 统计该类别的像素数量
            count = np.sum(mask == cid)

            if count > PIXEL_THRESHOLD:
                vec.append("1")
            else:
                vec.append("0")
                if count > 0:  # 说明本来有，但被我们过滤掉了
                    dropped_tags += 1

        # 如果一张图全是 0 (比如全是背景)，WSSS 训练会报错，所以这种图要跳过
        if "1" not in vec:
            continue

        line = f"{img_path} {' '.join(vec)}"
        lines.append(line)

    with open(SAVE_TXT, "w") as f:
        f.write("\n".join(lines))

    print(f"清洗完毕！生成了 {len(lines)} 条有效数据。")
    print(f"共过滤掉了 {dropped_tags} 个微小噪点标签。")
    print(f"新文件保存为: {SAVE_TXT}")


if __name__ == "__main__":
    generate_clean_tags()