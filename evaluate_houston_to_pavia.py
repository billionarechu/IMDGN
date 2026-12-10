import torch
import gc
import numpy as np
from torch.utils.data import DataLoader
import os
from dataset_houston_to_pavia import ImgDataset_test_bce
from networks.IMDGN import IMDGN
from tqdm import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix, cohen_kappa_score
import random
from utils.label_vision import label_vision_1d

# 设置随机种子
seed = 6
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
random.seed(seed)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.enabled = True

# 设置模型参数
in_ch = 144
out_ch = [500, 750, 500, 500, 500, 500, 300, 150]
spec_range = [65, 144]
padding = 0
class_num = 4
slice_size = 3
batch_size = 1024
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# 测试增强参数
use_test_augmentation = True  # 是否使用测试时的增强方法

# 模型路径前缀
model_path_prefix = r"checkpoints/IMDGN_houston_to_pavia/model"
models_to_test = range(1)  # 测试model0-model4


def test_with_augmentation(model, data, device):
    # 首先确保数据在正确的设备上
    img = data[0].to(device)
    aux = data[1].to(device)

    # 原始数据预测
    y_orig, _, _, _, _ = model(aux, img)
    pred_prob_orig = torch.sigmoid(y_orig)

    # 光谱增强 - 随机缩放光谱
    x_s_spec = img.clone()
    # 确保random_scales在同一设备上
    random_scales = torch.normal(mean=1.0, std=0.05, size=(x_s_spec.size(0), x_s_spec.size(1), 1, 1)).to(device)
    x_s_spec = x_s_spec * random_scales
    y_spec, _, _, _, _ = model(aux, x_s_spec)
    pred_prob_spec = torch.sigmoid(y_spec)

    # 噪声鲁棒性 - 添加少量高斯噪声
    # 直接在GPU上生成噪声
    noise = torch.normal(mean=0.0, std=0.01, size=img.shape).to(device)
    x_s_noise = img.clone() + noise
    y_noise, _, _, _, _ = model(aux, x_s_noise)
    pred_prob_noise = torch.sigmoid(y_noise)

    # 集成结果
    pred_prob = (pred_prob_orig + pred_prob_spec + pred_prob_noise) / 3.0
    pred = pred_prob.argmax(dim=1).flatten().cpu().numpy()

    return pred, pred_prob


def load_data():
    img = np.load("./data/IMDGN_houston_to_pavia/gen_PU/img_norm_all.npy")
    label = np.load("./data/IMDGN_houston_to_pavia/gen_PU/gt_norm_all.npy")

    # 如果需要切换数据集，取消下面的注释
    # img = np.load("data/IMDGN_houston_to_pavia/gen_PC/img_norm_all.npy")
    # label = np.load("data/IMDGN_houston_to_pavia/gen_PC/gt_norm_all.npy")

    img = torch.from_numpy(img).float()
    label = torch.LongTensor(label)

    test_set = ImgDataset_test_bce(img, label)
    del img, label
    gc.collect()

    return test_set


def evaluate_model(model_idx):
    # 加载测试集
    test_set = load_data()
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=True)

    # 定义并加载模型
    model_path = f"{model_path_prefix}{model_idx}.pth"
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        return None

    model = IMDGN(in_ch=in_ch, out_ch=out_ch, padding=padding, slice_size=slice_size, spec_range=spec_range,
                    class_num=class_num).to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True))

    # 测试
    gt_total = []
    pred_total = []
    row_col_total = []

    with torch.no_grad():
        loop = tqdm(enumerate(test_loader), total=len(test_loader))
        for i, data in loop:
            # 根据配置选择测试方法
            if use_test_augmentation:
                # 使用增强测试
                pred, pred_prob = test_with_augmentation(model, data, device)
            else:
                # 原始预测逻辑
                y_out_te, __, __, __, __ = model(data[1].to(device), data[0].to(device))
                pred_prob = torch.sigmoid(y_out_te)
                pred = pred_prob.argmax(dim=1).flatten().cpu().numpy()

            gt_te = data[2][:, :4].argmax(dim=1).flatten().cpu().numpy()
            row_col = data[2][:, 4:]

            gt_total.extend(gt_te)
            pred_total.extend(pred)
            row_col_total.extend(row_col)
            oa_batch = np.sum(gt_te - pred == 0) / data[0].shape[0]

            loop.set_description(f'Model {model_idx} [{i}/{len(test_loader)}]')
            loop.set_postfix(oa_batch=oa_batch, augmentation=use_test_augmentation)

    # 评估
    conf_matrix = confusion_matrix(gt_total, pred_total)
    accuracy = accuracy_score(gt_total, pred_total)
    kappa = cohen_kappa_score(gt_total, pred_total)

    # 【新增】统计各个类别的预测数目
    pred_counts = np.bincount(pred_total, minlength=class_num)

    # 计算每个类别的准确率
    class_acc = conf_matrix.diagonal() / conf_matrix.sum(axis=1)

    # 返回结果
    results = {
        'model_idx': model_idx,
        'oa': accuracy,
        'kappa': kappa,
        'class_acc': class_acc,
        'conf_matrix': conf_matrix,
        'gt_total': gt_total,
        'pred_total': pred_total,
        'row_col_total': row_col_total,
        'pred_counts': pred_counts  # 【新增】存入结果字典
    }

    return results


def main():
    print("开始评估多个模型...")
    all_results = []

    # 循环评估每个模型
    for model_idx in models_to_test:
        print(f"\n=== 评估模型 {model_idx} ===")
        results = evaluate_model(model_idx)
        if results:
            all_results.append(results)

            # 打印当前模型的结果
            print(f"\n模型 {model_idx} 评估结果:")
            print(f"整体准确率 (OA): {results['oa']:.4f}")
            print(f"Kappa系数: {results['kappa']:.4f}")

            # 【新增】打印各类预测数目
            print("每类预测数目 (Pred Counts):")
            for i, count in enumerate(results['pred_counts']):
                print(f"  类别 {i}: {count}")

            print("\n每类准确率:")
            for i, acc in enumerate(results['class_acc']):
                print(f"  类别 {i}: {acc:.4f}")

    # 计算统计信息
    if all_results:
        oa_values = [r['oa'] for r in all_results]
        kappa_values = [r['kappa'] for r in all_results]
        class_acc_values = np.array([r['class_acc'] for r in all_results])

        # 计算平均值和标准差
        oa_mean, oa_std = np.mean(oa_values), np.std(oa_values)
        kappa_mean, kappa_std = np.mean(kappa_values), np.std(kappa_values)
        class_acc_mean = np.mean(class_acc_values, axis=0)
        class_acc_std = np.std(class_acc_values, axis=0)

        # 打印统计结果
        print("\n\n======== 模型统计分析 ========")
        print(f"测试模型数量: {len(all_results)}")
        print(f"\n整体准确率 (OA): 平均值 = {oa_mean:.4f}, 标准差 = {oa_std:.4f}")
        print(f"Kappa系数: 平均值 = {kappa_mean:.4f}, 标准差 = {kappa_std:.4f}")

        print("\n每类准确率的统计:")
        for i in range(len(class_acc_mean)):
            print(f"类别 {i} {class_acc_mean[i] * 100 :.2f}±{class_acc_std[i] * 100:.2f}")



        last_result = all_results[-1]
        print("\n正在保存分类图...")
        # 调用绘图并传入配色（假设label_vision_1d支持传入colors参数，通常此类函数支持）
        label_vision_1d(last_result['pred_total'], last_result['row_col_total'], 610, 340, "./logs/pred_H1318_PU.png",
                        )
        label_vision_1d(last_result['gt_total'], last_result['row_col_total'], 610, 340, "./logs/gt_H1318_PU.png",
                    )
        print("图片已保存至 ./logs/ 目录下。")


if __name__ == "__main__":
    main()
