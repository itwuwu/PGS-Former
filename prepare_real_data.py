import os
import cv2
import pandas as pd
import numpy as np
import glob

# === 配置 ===
RAW_IMG_DIR = "data/raw_images"  # 把你下载的大图放这里
SAVE_DIR = "data/images"  # 切片保存位置
LABEL_EXCEL = "data/labels.xlsx"  # 标签Excel路径
TXT_PATH = "data/train.txt"  # 生成的训练列表
CROP_SIZE = 512
STRIDE = 512  # 步长，等于CROP_SIZE表示不重叠，小于则重叠
CLASSES = ["Building", "Road", "Car", "Vegetation"]  # 你的类别


def step1_crop_images():
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)

    raw_imgs = glob.glob(os.path.join(RAW_IMG_DIR, "*.*"))
    print(f"步骤1: 发现 {len(raw_imgs)} 张大图，开始切片...")

    cnt = 0
    generated_files = []

    for p in raw_imgs:
        img = cv2.imread(p)
        if img is None: continue
        h, w, _ = img.shape

        # 滑动窗口切图
        for y in range(0, h - CROP_SIZE + 1, STRIDE):
            for x in range(0, w - CROP_SIZE + 1, STRIDE):
                crop = img[y:y + CROP_SIZE, x:x + CROP_SIZE]
                save_name = f"real_{cnt:04d}.jpg"
                cv2.imwrite(os.path.join(SAVE_DIR, save_name), crop)
                generated_files.append(save_name)
                cnt += 1

    print(f"切片完成！共生成 {cnt} 张 {CROP_SIZE}x{CROP_SIZE} 的图片到 {SAVE_DIR}")
    return generated_files


def step2_create_excel_template(files):
    if os.path.exists(LABEL_EXCEL):
        print(f"步骤2: Excel 已存在，跳过生成模板。请手动打开 {LABEL_EXCEL} 进行打标。")
        return

    print(f"步骤2: 正在生成 Excel 模板...")
    df = pd.DataFrame(columns=['Filename'] + CLASSES)
    df['Filename'] = files
    # 默认全填 0，你需要手动改为 1
    for cls in CLASSES:
        df[cls] = 0

    df.to_excel(LABEL_EXCEL, index=False)
    print(f"!!! 请立即打开 {LABEL_EXCEL}，根据图片内容将对应列的 0 改为 1，然后保存关闭 !!!")


def step3_generate_txt():
    if not os.path.exists(LABEL_EXCEL):
        print("错误: 找不到 Excel 文件，无法生成 txt")
        return

    print("步骤3: 正在读取 Excel 并生成 train.txt ...")
    try:
        df = pd.read_excel(LABEL_EXCEL)
    except:
        print("读取 Excel 失败，请确保你已经保存并关闭了文件。")
        return

    lines = []
    for index, row in df.iterrows():
        name = row['Filename']
        # 获取标签向量 [1, 0, 1, 0]
        vec = [str(row[c]) for c in CLASSES]

        # 检查图片是否存在
        if os.path.exists(os.path.join(SAVE_DIR, name)):
            line = f"{name} {' '.join(vec)}"
            lines.append(line)

    with open(TXT_PATH, 'w') as f:
        f.write('\n'.join(lines))

    print(f"大功告成！已生成 {TXT_PATH}，包含 {len(lines)} 条有效数据。")
    print(f"类别顺序对应: {CLASSES}")


if __name__ == '__main__':
    # 1. 确保 data/raw_images 文件夹存在，并且你把大图放进去了
    if not os.path.exists(RAW_IMG_DIR):
        os.makedirs(RAW_IMG_DIR)
        print(f"请将你的原始大图放入 {RAW_IMG_DIR} 文件夹，然后重新运行脚本。")
    else:
        # 执行切片
        files = step1_crop_images()

        if len(files) > 0:
            # 生成 Excel 模板
            step2_create_excel_template(files)

            # --- 这一步通常需要你暂停脚本，去手动标完 Excel 再回来运行 ---
            # 为了演示，这里假设你已经标好了或者想直接生成（全0）
            input(">>> 请去打标签（修改Excel）。完成后按回车键继续生成 txt 文件...")

            step3_generate_txt()