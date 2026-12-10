import torch
import numpy as np
import gc
import os
import random
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from torch.utils.data import DataLoader
from networks.IMDGN import IMDGN
from dataset_houston_to_pavia import ImgDataset_test_bce


# ------------------ 1. 统一颜色配置 (核心) ------------------
# 这里定义 4 个类别的颜色，确保 Baseline 和 Ours 都用这组定义
def get_unified_cmap():
    # 颜色顺序：类0, 类1, 类2, 类3
    # 示例：红, 绿, 蓝, 黄
    colors = [
        [1.0, 0.0, 0.0],  # Class 0 -> 红色
        [0.0, 1.0, 0.0],  # Class 1 -> 绿色
        [0.0, 0.0, 1.0],  # Class 2 -> 蓝色
        [1.0, 1.0, 0.0],  # Class 3 -> 黄色
    ]
    return ListedColormap(colors)


# ------------------ 2. 全局参数 ------------------
seed = 6
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)

device = "cuda:0" if torch.cuda.is_available() else "cpu"
class_num = 4
best_model_idx = 0
use_test_augmentation = True

# 数据集配置 (以 PU 为例)
H, W = 610, 340
img_path = "./data/IMDGN_houston_to_pavia/gen_PU/img_norm_all.npy"
gt_path = "./data/IMDGN_houston_to_pavia/gen_PU/gt_norm_all.npy"
save_dir = "./vis_results_unified/"


# ------------------ 3. Ours 增强预测逻辑 ------------------
def test_with_augmentation(model, data, device):
    img, aux = data[0].to(device), data[1].to(device)
    # 原始 + 光谱增强 + 噪声增强
    y1, *_ = model(aux, img)

    x_spec = img * torch.normal(1.0, 0.05, size=(img.size(0), img.size(1), 1, 1)).to(device)
    y2, *_ = model(aux, x_spec)

    x_noise = img + torch.normal(0.0, 0.01, size=img.shape).to(device)
    y3, *_ = model(aux, x_noise)

    avg_prob = (torch.sigmoid(y1) + torch.sigmoid(y2) + torch.sigmoid(y3)) / 3.0
    return avg_prob.argmax(dim=1).cpu().numpy()


# ------------------ 4. 执行推理并生成 2D 矩阵 ------------------
if not os.path.exists(save_dir): os.makedirs(save_dir)

img_data = np.load(img_path)
gt_data = np.load(gt_path)
test_loader = DataLoader(ImgDataset_test_bce(torch.from_numpy(img_data).float(),
                                             torch.LongTensor(gt_data)), batch_size=1024, shuffle=False)

model = IMDGN(in_ch=144, out_ch=[500, 750, 500, 500, 500, 500, 300, 150],
                padding=0, slice_size=3, spec_range=[65, 144], class_num=class_num).to(device)
model.load_state_dict(torch.load(f"checkpoints/IMDGN_houston_to_pavia/model{best_model_idx}.pth", weights_only=True))
model.eval()

# 创建全黑背景图 (假设背景为 -1 或 0，取决于你的显示逻辑)
# 我们先用一个无效值填充
pred_map = np.zeros((H, W)) - 1
gt_map = np.zeros((H, W)) - 1

print("Inference starting...")
with torch.no_grad():
    for data in test_loader:
        preds = test_with_augmentation(model, data, device) if use_test_augmentation else \
            torch.sigmoid(model(data[1].to(device), data[0].to(device))[0]).argmax(dim=1).cpu().numpy()

        gts = data[2][:, :class_num].argmax(dim=1).numpy()
        coords = data[2][:, 4:].numpy().astype(int)  # [N, 2] -> row, col

        # 根据坐标把预测值填回 2D 地图
        for i in range(len(preds)):
            r, c = coords[i]
            val = preds[i] if preds[i] < class_num else preds[i]
            pred_map[r, c] = preds[i]
            gt_map[r, c] = gts[i]
    unique_preds = np.unique(pred_map)
    print(f"预测图中包含的类别索引有: {unique_preds}")

    # --- 在此处插入统计代码 ---
    print("\n" + "=" * 30)
    print(f"[{'Ours (TTA)' if use_test_augmentation else 'Ours (Normal)'}] 像素类别分布统计:")
    for i in range(class_num):
        count = np.sum(pred_map == i)
        color_name = ["红色", "绿色", "蓝色", "黄色"][i]
        print(f"类别 {i} ({color_name}): {count} 个像素")

    background_count = np.sum(pred_map == -1)
    print(f"背景 (-1): {background_count} 个像素")
    print("=" * 30 + "\n")
    # --- 插入结束 ---

# ------------------ 5. 统一绘图函数 ------------------
def save_map(data_map, path, title):
    plt.figure(figsize=(10, 10))
    # 使用统一调色盘，并设置背景色（如果值为-1则不显示或设为黑色）
    my_cmap = get_unified_cmap()
    my_cmap.set_bad(color='black')  # 设置背景像素颜色

    masked_map = np.ma.masked_where(data_map < 0, data_map)
    plt.imshow(masked_map, cmap=my_cmap)
    plt.axis('off')
    plt.title(title)
    plt.savefig(path, bbox_inches='tight', pad_inches=0, dpi=300)
    plt.close()


save_map(pred_map, os.path.join(save_dir, "ours_map.png"), "Ours Classification")
save_map(gt_map, os.path.join(save_dir, "gt_map.png"), "Ground Truth")

print(f"Done! Results saved in {save_dir}")
