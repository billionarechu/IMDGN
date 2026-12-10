import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
import time
import gc
from tqdm import tqdm
import random

from dataset_houston_to_pavia import ImgDataset_train
from networks.IMDGN import IMDGN
from loss import SimiValue, DiffLoss, SDPloss

# 删除绘制曲线的导入
# from utils.draw_loss_curve import draw_loss_curve
from utils.cls_weight_calculation import weight_calc_HSI
from sklearn.metrics import accuracy_score
from utils.lr_adjust import lr_adj

# =================== 噪声参数 ===================
# 高斯噪声参数
enable_gaussian_noise = False  # 启用/禁用高斯噪声
gaussian_noise_sigma = 0.01  # 高斯噪声的标准差（初始设置为较小值）
per_band_noise = True  # 如果为True，对每个波段应用不同噪声；如果为False，对所有波段应用相同噪声
noise_prob = 1.0  # 对批次应用噪声的概率（1.0=应用于所有批次）
# =======================================================

seed = 6

np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
random.seed(seed)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.enabled = True

f = open("./logs/train_logs.txt", 'w')
f.write("Training loss logs:")
f.write("\n")
f.close()

# set model paras
in_ch = 144
out_ch = [500, 750, 500, 500, 500, 500, 300, 150]
spec_range = [65, 144]
padding = 0
class_num = 4
slice_size = 3
batch_size = 1024
num_epoch = 10
learning_rate = 0.006
device = "cuda:0"
# device = "cpu"
w = [1, 3, 10]

train_loss_list = []

# load train data H13 or H18
img_1 = np.load("data/IMDGN_houston_to_pavia/gen_H13/img_norm_all.npy")
img_1 = torch.from_numpy(img_1).float()
img_2 = np.load("data/IMDGN_houston_to_pavia/gen_H18/img_norm_all.npy")
img_2 = torch.from_numpy(img_2).float()
label_1 = np.load("data/IMDGN_houston_to_pavia/gen_H13/gt_norm_all.npy")
label_2 = np.load("data/IMDGN_houston_to_pavia/gen_H18/gt_norm_all.npy")

label_1 = torch.LongTensor(label_1)
label_2 = torch.LongTensor(label_2)

data_and_label = (img_1, label_1, img_2, label_2)
del img_1, img_2, label_1, label_2

train_set = ImgDataset_train(*data_and_label)
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

del data_and_label
gc.collect()

# calculate the number of samples
label_all = []
for i, data in enumerate(train_loader):
    for j in range(data[2].shape[0]):
        label_all.append(data[2][j].tolist())
        label_all.append(data[5][j].tolist())

label_all = torch.tensor(label_all).argmax(dim=1) + 1
label_all = label_all.numpy()
weight_cls = weight_calc_HSI(label_all, cls_id=list(range(1, class_num + 1)))
print(weight_cls)

# define and load model
model = IMDGN(in_ch=in_ch, out_ch=out_ch, padding=padding, slice_size=slice_size, spec_range=spec_range,
                class_num=class_num).to(device)

# define loss functions
loss_classify = nn.BCEWithLogitsLoss(reduction='mean', pos_weight=weight_cls.to(device))
simi_cal = SimiValue()
loss_diff = DiffLoss()
loss_prog = SDPloss()


# 添加高斯噪声到光谱数据的函数
def add_gaussian_noise(data, sigma=0.01, per_band=True):
    """
    参数:
        data: 输入的光谱数据张量
        sigma: 高斯噪声的标准差
        per_band: 如果为True，对每个波段应用不同噪声；如果为False，对所有波段应用相同噪声
    返回:
        带噪声的数据张量
    """
    if not enable_gaussian_noise or random.random() > noise_prob:
        return data

    # 创建副本以避免修改原始数据
    noisy_data = data.clone()
    # 获取数据形状信息
    data_shape = data.shape
    # 根据数据维度生成合适的噪声
    if per_band:
        # 对每个元素应用不同的噪声
        noise = torch.randn_like(data) * sigma
    else:
        noise = torch.randn(data_shape[0], 1, 1, 1) * sigma
        noise = noise.repeat(1, data_shape[1], data_shape[2], data_shape[3])
    # 向数据添加噪
    noisy_data = noisy_data + noise

    return noisy_data


# train
time_start = time.time()

for epoch in range(num_epoch):
    f = open("./logs/train_logs.txt", 'a')
    epoch_start_time = time.time()
    train_loss = 0.0

    model.train()

    loop = tqdm(enumerate(train_loader), total=len(train_loader))
    loop_len = len(loop)
    for i, data in loop:
        num_iters = epoch * loop_len + i + 1
        optimizer, learning_rate = lr_adj(num_iters, learning_rate, model)
        optimizer.zero_grad()

        # 向输入数据添加高斯噪声
        noisy_data_0 = add_gaussian_noise(data[0], sigma=gaussian_noise_sigma, per_band=per_band_noise)
        noisy_data_3 = add_gaussian_noise(data[3], sigma=gaussian_noise_sigma, per_band=per_band_noise)

        # img_all_1, label_all_1, img_all_2, label_all_2 (使用带噪声的数据)
        y_out_1, side_1_1, side_1_2, side_1_3, side_1_4 = model(data[1].to(device), noisy_data_0.to(device))
        y_out_2, side_2_1, side_2_2, side_2_3, side_2_4 = model(data[4].to(device), noisy_data_3.to(device))

        cons_flag = torch.full([data[0].shape[0]], -1).to(device)
        for batch in range(data[0].shape[0]):
            cons = data[2][batch].equal(data[5][batch])
            if cons:
                cons_flag[batch] = 1

        # loss1
        bce_weight_1 = torch.full(data[2].size(), 1, device=device)
        bce_weight_1[data[2] > 0.5] = 2
        bce_weight_2 = torch.full(data[5].size(), 1, device=device)
        bce_weight_2[data[5] > 0.5] = 2

        loss1_1 = loss_classify(y_out_1, data[2].float().to(device))
        loss1_2 = loss_classify(y_out_2, data[5].float().to(device))

        loss1 = 1 * torch.mean(bce_weight_1 * loss1_1) + 1 * torch.mean(bce_weight_2 * loss1_2)

        # calculate the similarity between the two domains
        simi_1 = simi_cal(side_1_1, side_2_1)
        simi_2 = simi_cal(side_1_2, side_2_2)
        simi_3 = simi_cal(side_1_3, side_2_3)
        simi_4 = simi_cal(side_1_4, side_2_4)

        similarity_all = [simi_1, simi_2, simi_3, simi_4]

        # loss2
        loss2_1 = loss_diff(simi_1, cons_flag)
        loss2_2 = loss_diff(simi_2, cons_flag)
        loss2_3 = loss_diff(simi_3, cons_flag)
        loss2_4 = loss_diff(simi_4, cons_flag)

        loss2 = 1 * loss2_1 + 1 * loss2_2 + 1 * loss2_3 + 1 * loss2_4

        # loss3
        loss3 = loss_prog(similarity_all, cons_flag)

        batch_loss = w[0] * loss1 + w[1] * loss2 + w[2] * loss3

        batch_loss.backward()
        optimizer.step()

        with torch.no_grad():
            train_loss += batch_loss.item()
            gt_1 = data[2].argmax(dim=1).flatten().cpu().numpy()
            pred_1 = y_out_1.argmax(dim=1).flatten().cpu().numpy()
            gt_2 = data[5].argmax(dim=1).flatten().cpu().numpy()
            pred_2 = y_out_2.argmax(dim=1).flatten().cpu().numpy()
            oa_1 = accuracy_score(gt_1, pred_1)
            oa_2 = accuracy_score(gt_2, pred_2)

        # 在TQDM进度条中显示更多信息
        loop.set_description(f'轮次 [{epoch + 1}/{num_epoch}]')
        loop.set_postfix(分类损失=loss1.item(), 差异损失=loss2.item(), 渐进损失=loss3.item(),
                         批次损失=batch_loss.item(), 学习率=optimizer.state_dict()['param_groups'][0]['lr'],
                         准确率1=oa_1, 准确率2=oa_2, 噪声强度=gaussian_noise_sigma)
        optimizer.zero_grad()

    # Save model with indication of noise in filename
    torch.save(model.state_dict(), f'./checkpoints/IMDGN_houston_to_pavia/model{epoch}.pth')
    if enable_gaussian_noise:
        print('[%03d/%03d] %2.2f 秒 训练损失: %3.6f 噪声: %1.4f' %
              (epoch + 1, num_epoch, time.time() - epoch_start_time, train_loss, gaussian_noise_sigma))

        f.write('[%03d/%03d] %2.2f 秒 训练损失: %3.6f 噪声: %1.4f\n' %
                (epoch + 1, num_epoch, time.time() - epoch_start_time, train_loss, gaussian_noise_sigma))
    else:
        print('[%03d/%03d] %2.2f 秒 训练损失: %3.6f  '%
              (epoch + 1, num_epoch, time.time() - epoch_start_time, train_loss))

        f.write('[%03d/%03d] %2.2f 秒 训练损失: %3.6f ' %
                (epoch + 1, num_epoch, time.time() - epoch_start_time, train_loss))
    f.close()

    train_loss_list.append(train_loss)

time_end = time.time()

# 删除绘制损失曲线的部分
# epoch_list = [(i + 1) for i in range(num_epoch)]
# draw_loss_curve(epoch_list, train_loss=train_loss_list,
#                title=f'Training Loss (Gaussian Noise: σ={gaussian_noise_sigma})')
print("训练时间:", time_end - time_start, 's')
if enable_gaussian_noise:
  print(f"训练完成，使用高斯噪声 σ={gaussian_noise_sigma}")
f.close()
