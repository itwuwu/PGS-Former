# check_labels.py
path = "data/train_loveda.txt"
print(f"正在检查: {path}")

with open(path, "r") as f:
    lines = f.readlines()

print(f"总行数: {len(lines)}")
print("前5行数据样例:")
for i in range(5):
    print(lines[i].strip())

# 统计一下有多少个 1
total_ones = 0
total_slots = 0
for line in lines:
    parts = line.strip().split()
    labels = [int(x) for x in parts[1:]] # 除去文件名
    total_ones += sum(labels)
    total_slots += len(labels)

print("-" * 20)
print(f"标签密度: {total_ones / total_slots * 100:.2f}%")
print("如果这个数字接近 100%，说明标签生成错了（全变成1了）！")
print("正常 LoveDA 应该在 30% - 50% 之间（因为一张图不可能同时有所有东西）。")