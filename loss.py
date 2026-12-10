import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import linalg as LA
import numpy as np
from sklearn.cluster import KMeans

class SimplePrototypeMixupLoss(nn.Module):
    """简化版原型混合学习损失"""

    def __init__(self, alpha=1.0, n_clusters=50):
        super(SimplePrototypeMixupLoss, self).__init__()
        self.alpha = alpha
        self.n_clusters = n_clusters

    def forward(self, features_d1, features_d2):
        """
        features_d1: 域1的特征 [batch_size, C, H, W] 或 [batch_size, feat_dim]
        features_d2: 域2的特征 [batch_size, C, H, W] 或 [batch_size, feat_dim]
        """
        device = features_d1.device
        batch_size = features_d1.size(0)

        # 将特征展平为2D张量
        if features_d1.dim() > 2:
            f1_shape = features_d1.shape
            features_d1 = features_d1.view(batch_size, -1)
            features_d2 = features_d2.view(batch_size, -1)

        # 组合两个域的特征用于聚类
        all_features = torch.cat([features_d1, features_d2], dim=0)
        all_features_np = all_features.detach().cpu().numpy()

        # 使用K-means聚类
        n_clusters = min(self.n_clusters, all_features_np.shape[0])
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(all_features_np)
        centroids = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
        labels = torch.tensor(kmeans.labels_, dtype=torch.long, device=device)

        # 分离两个域的聚类标签
        d1_labels = labels[:batch_size]
        d2_labels = labels[batch_size:]

        # 为每个样本获取对应的原型
        d1_prototypes = centroids[d1_labels]
        d2_prototypes = centroids[d2_labels]

        # 生成混合系数
        lam = np.random.beta(self.alpha, self.alpha)

        # 混合原型和特征
        mixed_prototypes = lam * d1_prototypes + (1 - lam) * d2_prototypes
        mixed_features = lam * features_d1 + (1 - lam) * features_d2

        # 计算混合损失
        loss = F.mse_loss(mixed_features, mixed_prototypes)

        return loss


# similarity calculate
class SimiValue(nn.Module):
    def __init__(self):
        super(SimiValue, self).__init__()

    def forward(self, feature_1, feature_2):
        """
        :param feature_1:  [b, N, 1, 1]
        :param feature_2:  [b, N, 1, 1]
        :return:
        """
        # cosine
        norm_1 = LA.norm(feature_1, dim=1)
        norm_2 = LA.norm(feature_2, dim=1)

        dot_12 = torch.sum(feature_1 * feature_2, dim=1).cuda()
        similarity = dot_12 / (norm_1 * norm_2)
        # print(torch.min(similarity).item(), torch.max(similarity).item())
        return similarity


# loss2 DiffLoss
class DiffLoss(nn.Module):
    def __init__(self):
        super(DiffLoss, self).__init__()

    def forward(self, similarity, cons_flag):
        """
        :param similarity: 余弦相似度
        :param cons_flag: [batch_size] tensor 1/-1 正/负样本的标记
        :return:
        """
        diff_vec = -1 * similarity * cons_flag
        diff_loss = torch.mean(diff_vec)

        return diff_loss


# loss3 SDPloss
class SDPloss(nn.Module):
    def __init__(self):
        super(SDPloss, self).__init__()

    def forward(self, similarity_all, cons_flag, rate=0.2):
        """
        :param similarity_all: tuple ([batch_size], [batch_size], ...) 不同层特征的相似度的集合 按由从浅到深排列
        :param cons_flag: [batch_size] 1/-1 正/负样本的标记
        :param rate: 参考值比例
        :return:
        """
        # 每个batch计算loss
        pair_num = len(similarity_all)
        layer_weight = torch.tensor(range(pair_num)) / pair_num

        prog_vec = 0
        for i in range(pair_num - 1):
            prog_vec += (similarity_all[i] - similarity_all[i + 1] - cons_flag * rate * layer_weight[i + 1]) * \
                        (similarity_all[i] - similarity_all[i + 1] - cons_flag * rate * layer_weight[i + 1])

        # loss
        prog_loss = torch.mean(prog_vec)

        return prog_loss


