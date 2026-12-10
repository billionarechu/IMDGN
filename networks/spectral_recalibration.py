import torch
import torch.nn as nn
from .baseblock import conv_block3, conv11_block, conv_block2, conv_block1


def trans_fwd(data):
    """
    :param data: [b, c, slice_size, slice_size]
    :return: data_trans: [b, slice_size×slice_size, c, 1]
    """
    b, c, slice_size, __ = data.shape
    data_trans = data.permute(0, 2, 3, 1)
    data_trans = data_trans.reshape(b, slice_size**2, c)
    data_trans = data_trans.unsqueeze(dim=-1)

    return data_trans


def trans_bwd(data, slice_size):
    """
    :param data: [b, slice_size×slice_size, c, 1]
    :param slice_size:
    :return: data_trans: [b, c, slice_size, slice_size]
    """
    b, __, c, __ = data.shape
    data_trans = data.reshape(b, slice_size, slice_size, c)
    data_trans = data_trans.permute(0, 3, 1, 2)

    return data_trans


# 新增一个简单的3x3卷积块，确保输出维度与输入相同
class ConvSame(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(ConvSame, self).__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class MultiScaleBlock(nn.Module):
    """多尺度特征提取模块，确保所有分支输出尺寸相同"""
    def __init__(self, in_ch, out_ch):
        super(MultiScaleBlock, self).__init__()
        # 确保输出通道数与输入相同
        self.out_channels = in_ch
        
        # 计算每个分支的输出通道数
        branch_channels = self.out_channels // 4
        
        # 1x1卷积分支
        self.branch1x1 = nn.Sequential(
            nn.Conv2d(in_ch, branch_channels, kernel_size=1, padding=0),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )
        
        # 3x3卷积分支
        self.branch3x3 = ConvSame(in_ch, branch_channels)
        
        # 模拟5x5卷积分支
        self.branch5x5 = nn.Sequential(
            ConvSame(in_ch, branch_channels//2),
            ConvSame(branch_channels//2, branch_channels)
        )
        
        # 池化分支
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_ch, branch_channels, kernel_size=1, padding=0),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )
        
        # 融合层 - 使用正确的输入通道数 (branch_channels * 4)
        self.fusion = nn.Sequential(
            nn.Conv2d(branch_channels * 4, self.out_channels, kernel_size=1, padding=0),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        branch1x1 = self.branch1x1(x)
        branch3x3 = self.branch3x3(x)
        branch5x5 = self.branch5x5(x)
        branch_pool = self.branch_pool(x)
        
        # 沿通道维度拼接
        outputs = torch.cat([branch1x1, branch3x3, branch5x5, branch_pool], 1)
        
        # 应用融合层
        result = self.fusion(outputs)
        return result


class SpectralRecalibration(nn.Module):
    def __init__(self, in_ch, padding, slice_size: int, spec_range: list, use_multiscale=False):
        super(SpectralRecalibration, self).__init__()
        self.slice_size = slice_size
        self.spec_range = spec_range
        self.use_multiscale = use_multiscale
        
        # 权重计算模块
        self.wt_calc = nn.Sequential(conv_block3(in_ch, in_ch, padding=padding),
                                     nn.Softmax(dim=1))

        # 基础卷积模块
        self.conv1 = conv11_block(in_ch=slice_size ** 2)
        self.conv21 = conv11_block(in_ch=spec_range[0])
        self.conv22 = conv11_block(in_ch=spec_range[1]-spec_range[0])
        if len(self.spec_range) > 2:
            self.conv23 = conv11_block(in_ch=spec_range[2]-spec_range[1])
        else:
            pass
            
        # 多尺度特征提取模块 (如果启用)
        if self.use_multiscale:
            self.ms_block1 = MultiScaleBlock(spec_range[0], spec_range[0])
            self.ms_block2 = MultiScaleBlock(spec_range[1]-spec_range[0], spec_range[1]-spec_range[0])
            if len(self.spec_range) > 2:
                self.ms_block3 = MultiScaleBlock(spec_range[2]-spec_range[1], spec_range[2]-spec_range[1])

    def forward(self, x):
        tup = ()
        wt = self.wt_calc(x)

        # 处理第一个频谱范围
        spec1 = x[:, :self.spec_range[0]]
        spec1 = trans_fwd(spec1)
        spec1 = self.conv1(spec1)
        spec1 = trans_bwd(spec1, self.slice_size)
        
        # 如果启用多尺度提取，应用多尺度模块
        if self.use_multiscale:
            spec1 = self.ms_block1(spec1)
        
        spec1 = self.conv21(spec1)
        tup = tup + tuple(spec1.unsqueeze(dim=0))

        # 处理第二个频谱范围
        spec2 = x[:, self.spec_range[0]:self.spec_range[1]]
        spec2 = trans_fwd(spec2)
        spec2 = self.conv1(spec2)
        spec2 = trans_bwd(spec2, self.slice_size)
        
        # 如果启用多尺度提取，应用多尺度模块
        if self.use_multiscale:
            spec2 = self.ms_block2(spec2)
            
        spec2 = self.conv22(spec2)
        tup = tup + tuple(spec2.unsqueeze(dim=0))

        # 处理第三个频谱范围（如果存在）
        if len(self.spec_range) > 2:
            spec3 = x[:, self.spec_range[1]:self.spec_range[2]]
            spec3 = trans_fwd(spec3)
            spec3 = self.conv1(spec3)
            spec3 = trans_bwd(spec3, self.slice_size)
            
            # 如果启用多尺度提取，应用多尺度模块
            if self.use_multiscale:
                spec3 = self.ms_block3(spec3)
                
            spec3 = self.conv23(spec3)
            tup = tup + tuple(spec3.unsqueeze(dim=0))
        else:
            pass

        spec = torch.cat(tup, dim=1)
        y = wt*spec

        return y

