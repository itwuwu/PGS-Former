import os
import cv2
import numpy as np
import random

# 配置
ROOT_DIR = "data"
IMG_DIR = os.path.join(ROOT_DIR, "images")
LIST_PATH = os.path.join(ROOT_DIR, "train.txt")
NUM_IMAGES = 20  # 生成20张图
IMG_SIZE = 512


# 类别定义: [Background, Building(Red), Car(Blue)]
# 注意：WSSS中通常第一类是背景，但标签向量里我们只标记前景
# 这里我们假设标签向量长度为 2: [Building, Car]

def generate_data():
    if not os.path.exists(IMG_DIR):
        os.makedirs(IMG_DIR)

    lines = []
    print(f"正在生成 {NUM_IMAGES} 张测试图片到 {IMG_DIR} ...")

    for i in range(NUM_IMAGES):
        # 1. 创建黑色背景 + 随机噪声 (模拟复杂的地面纹理)
        img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        noise = np.random.randint(0, 50, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        img = cv2.add(img, noise)

        # 随机决定这张图里有什么
        has_building = random.random() > 0.3
        has_car = random.random() > 0.3

        # 标签向量: [Building, Car] (1表示存在，0表示不存在)
        label_vec = [0, 0]

        # 2. 画房子 (红色矩形)
        if has_building:
            label_vec[0] = 1
            # 随机画 1-3 个房子
            for _ in range(random.randint(1, 3)):
                x, y = random.randint(50, 400), random.randint(50, 400)
                w, h = random.randint(50, 100), random.randint(50, 100)
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), -1)  # Red

        # 3. 画车 (蓝色小圆点)
        if has_car:
            label_vec[1] = 1
            # 随机画 2-5 辆车
            for _ in range(random.randint(2, 5)):
                x, y = random.randint(20, 480), random.randint(20, 480)
                cv2.circle(img, (x, y), 10, (255, 0, 0), -1)  # Blue

        # 4. 保存图片
        filename = f"image_{i}.jpg"
        cv2.imwrite(os.path.join(IMG_DIR, filename), img)

        # 5. 记录标签
        # 格式: filename label1 label2
        line = f"{filename} {label_vec[0]} {label_vec[1]}"
        lines.append(line)

    # 保存标签文件
    with open(LIST_PATH, 'w') as f:
        f.write('\n'.join(lines))

    print(f"完成！标签文件已保存至 {LIST_PATH}")
    print("类别定义: Index 0 = Building (Red), Index 1 = Car (Blue)")


if __name__ == '__main__':
    generate_data()