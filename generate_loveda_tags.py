import os
import glob
import cv2
import numpy as np

# ==========================================
# [核心修改] 这里改成你的真实路径
# 加上 r 前缀是为了防止 Windows 路径中的斜杠被转义
# 假设你的 Train 文件夹就在 2021LoveDA 下面
# ==========================================
DATA_ROOT = r"D:\study\2021LoveDA\Train"

SAVE_TXT = "data/train_loveda.txt"

# LoveDA 关注的前景类别 (不含背景)
# 对应 ID: 2:建筑, 3:道路, 4:水体, 5:荒地, 6:森林, 7:农业
CLASS_IDS = [2, 3, 4, 5, 6, 7]


def generate_loveda_tags():
    # 确保保存目录存在
    if not os.path.exists("data"):
        os.makedirs("data")

    # 搜索路径逻辑：D:\study\2021LoveDA\Train\Urban\images_png\*.png
    # "*" 会匹配 Urban 和 Rural 两个子文件夹
    search_pattern = os.path.join(DATA_ROOT, "*", "images_png", "*.png")
    img_files = glob.glob(search_pattern)

    print(f"正在搜索路径: {search_pattern}")
    print(f"找到 {len(img_files)} 张图片，开始生成标签...")

    if len(img_files) == 0:
        print("错误：没有找到图片！请检查 DATA_ROOT 路径下是否有 Urban/Rural 文件夹。")
        return

    lines = []
    for i, img_path in enumerate(img_files):
        # 找到对应的 mask 路径
        # 逻辑：把路径里的 images_png 替换为 masks_png
        mask_path = img_path.replace("images_png", "masks_png")

        if not os.path.exists(mask_path):
            # 尝试另一种常见后缀，有些数据集解压后 mask 是 .tif
            mask_path = mask_path.replace(".png", ".tif")
            if not os.path.exists(mask_path):
                print(f"Mask missing: {mask_path}")
                continue

        # 读取 Mask (0:背景, 1:背景, 2:建筑...)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            print(f"无法读取 Mask: {mask_path}")
            continue

        # 获取图里所有的像素值
        unique_values = np.unique(mask)

        # 生成 One-hot 标签向量
        vec = []
        for cid in CLASS_IDS:
            if cid in unique_values:
                vec.append("1")
            else:
                vec.append("0")

        # 存入绝对路径，这样训练代码就不用操心 root_dir 了
        line = f"{img_path} {' '.join(vec)}"
        lines.append(line)

        if i % 100 == 0:
            print(f"已处理 {i}/{len(img_files)} 张...")

    with open(SAVE_TXT, "w") as f:
        f.write("\n".join(lines))

    print(f"生成完毕！标签文件已保存到: {os.path.abspath(SAVE_TXT)}")
    print(f"共包含 {len(lines)} 条有效数据。")


if __name__ == "__main__":
    generate_loveda_tags()