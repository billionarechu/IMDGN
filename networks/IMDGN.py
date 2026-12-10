import torch.nn as nn
from .baseblock import conv_block1, conv_block4, conv_block2,conv_block2_ssm,conv_block4_ssm,conv_block1_ssm
from .spectral_recalibration import SpectralRecalibration

# =================== Dropout参数 ===================
# Dropout比率设置
dropout_enable = False  # 启用/禁用Dropout
feature_dropout_rate = 0  # 特征提取部分的Dropout比率
classifier_dropout_rate = 0.01  # 分类器部分的Dropout比率
# =======================================================

# =================== 多尺度特征提取参数 ===================
use_multiscale_feature = False # 是否启用多尺度特征提取
# =======================================================

class InterDomainMamba(nn.Module):
    def __init__(self, in_ch, out_ch: list, padding=0):
        super(InterDomainMamba, self).__init__()
        #conv_block_4才处理后的特征再处理的模块
        self.block1 = conv_block4_ssm(in_ch, out_ch[0], padding=padding)
        self.block2 = conv_block4_ssm(out_ch[0], out_ch[1], padding=0)
        self.block3 = conv_block4(out_ch[1], out_ch[2], padding=0)
        self.block4 = conv_block4(out_ch[2], out_ch[3], padding=0)
        
        # 添加Dropout层
        if dropout_enable:
            self.dropout = nn.Dropout(feature_dropout_rate)

    def forward(self, x, x_side: list):
        y_main_1, y_side_1 = self.block1(x, x_side[0])
        y_main_2, y_side_2 = self.block2(y_main_1, x_side[1])
        y_main_3, y_side_3 = self.block3(y_main_2, x_side[2])
        y_main_4, y_side_4 = self.block4(y_main_3, x_side[3])
        
        if dropout_enable:
            y_main_4 = self.dropout(y_main_4)

        return y_main_1, y_main_2, y_main_3, y_main_4, y_side_1, y_side_2, y_side_3, y_side_4

class IMDGN(nn.Module):
    def __init__(self, in_ch, out_ch: list, padding, slice_size: int, spec_range: list, class_num: int, use_multiscale=use_multiscale_feature):
        super(IMDGN, self).__init__()


        # SpectralRecalibration: 特征提取模块，用于从源域提取属性特征
        # 传递use_multiscale参数控制是否启用多尺度特征提取
        self.spectral_recalibration = SpectralRecalibration(in_ch, padding, slice_size, spec_range, use_multiscale=use_multiscale)

        # 提取源域的特定特征
        self.intra_1 = conv_block2_ssm(in_ch, out_ch[0], padding=padding)
        self.intra_2 = conv_block2_ssm(out_ch[0], out_ch[1])
        self.intra_3 = conv_block2(out_ch[1], out_ch[2])
        self.intra_4 = conv_block2(out_ch[2], out_ch[3])

        # 跨域特征提取模块：用于提取源域之间的通用特征
        self.inter_domain_stem = nn.Sequential(conv_block1(in_ch, out_ch[4]), conv_block1(out_ch[4], out_ch[5]))
        self.inter_domain_mamba = InterDomainMamba(out_ch[5], [out_ch[0], out_ch[1], out_ch[2], out_ch[3]], padding=padding)

        # 添加Dropout层
        if dropout_enable:
            self.dropout1 = nn.Dropout(feature_dropout_rate)
            self.dropout2 = nn.Dropout(feature_dropout_rate)

        # 最终的分类器，输出为最终的类别
        classifier_layers = [
            nn.Flatten(),
            nn.Linear(slice_size * slice_size * out_ch[3], out_ch[6]),
            nn.ReLU(inplace=True)
        ]
        
        if dropout_enable:
            classifier_layers.append(nn.Dropout(classifier_dropout_rate))
            
        classifier_layers.extend([
            nn.Linear(out_ch[6], out_ch[7]),
            nn.ReLU(inplace=True)
        ])
        
        if dropout_enable:
            classifier_layers.append(nn.Dropout(classifier_dropout_rate))
            
        classifier_layers.append(nn.Linear(out_ch[7], class_num))
        
        self.classifier = nn.Sequential(*classifier_layers)

    def forward(self, x_intra, x_inter):
        # 处理源域数据（intra-domain）
        y_intra = self.spectral_recalibration(x_intra)  # 从源域数据中提取属性特征
        y_intra_1 = self.intra_1(y_intra)
        y_intra_2 = self.intra_2(y_intra_1)
        y_intra_3 = self.intra_3(y_intra_2)
        y_intra_4 = self.intra_4(y_intra_3)
        
        if dropout_enable:
            y_intra_4 = self.dropout1(y_intra_4)

        # 处理跨域数据（inter-domain）
        y_inter = self.inter_domain_stem(x_inter)  # 跨域特征提取
        if dropout_enable:
            y_inter = self.dropout2(y_inter)
            
        x_side = [y_intra_1, y_intra_2, y_intra_3, y_intra_4]
        _, _, _, y_inter_4, y_side_1, y_side_2, y_side_3, y_side_4 = self.inter_domain_mamba(y_inter, x_side)
        y = self.classifier(y_inter_4).squeeze()
        return y, y_side_1, y_side_2, y_side_3, y_side_4
