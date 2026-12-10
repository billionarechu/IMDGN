import torch
import torch.nn as nn
from einops import rearrange
from .mamba import SSM

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x): # x 的输入格式是：[batch_size, C, H, W]
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)



class conv_block1(nn.Module):
    def __init__(self, in_ch, out_ch, padding=0):
        super(conv_block1, self).__init__()
        self.net = nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=padding),
                                 nn.BatchNorm2d(out_ch),
                                 nn.ReLU(inplace=True),
                                 nn.Conv2d(out_ch, out_ch, kernel_size=1, stride=1, padding=0),
                                 nn.BatchNorm2d(out_ch),
                                 nn.ReLU(inplace=True))

    def forward(self, x):
        y = self.net(x)

        return y

class conv_block1_ssm(nn.Module):
    def __init__(self, in_ch, out_ch, padding=0, ssm_ratio=2, d_state=16):
        """
        改进版conv_block1，集成了SSM模块和通道注意力，保证输入和输出形状相同。
        参数：
          in_ch: 输入通道数
          out_ch: 输出通道数（需要与SSM的d_model对齐）
          padding: 卷积层填充参数
          ssm_ratio: SSM内部扩展比例（默认2）
          d_state: 状态空间维度（推荐设置为通道数的1/4~1/6）
        """
        super().__init__()
        # 主路径-1：初步卷积，将输入特征映射到 out_ch
        self.net_block1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, padding=padding),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        # 集成 SSM 模块
        self.ssm = SSM(
            d_model=out_ch,  # 与卷积输出通道对齐
            ssm_ratio=ssm_ratio,  # 控制内部扩展维度
            d_state=d_state,  # 状态空间维度
            dt_rank="auto",  # 自动计算时间步秩
            gaussian=False  # 不使用高斯初始化
        )
        # 主路径-2：后续卷积和通道注意力
        self.ca = ChannelAttention(out_ch)
        self.net_block2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, padding=0),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        # 跳跃连接：当in_ch != out_ch时，调整维度保证输入输出形状相同
        if in_ch != out_ch:
            self.skip_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, padding=padding)
        else:
            self.skip_conv = nn.Identity()

    def forward(self, x):
        # 保存输入用于残差连接
        identity = self.skip_conv(x)

        # 主路径处理：初步卷积
        y = self.net_block1(x)  # [B, out_ch, H, W]

        # 调整形状以适配 SSM 模块：转换为序列格式 [B, L, C]
        B, C, H, W = y.shape
        y_seq = rearrange(y, "b c h w -> b (h w) c")
        y_seq = self.ssm(y_seq)
        y = rearrange(y_seq, "b (h w) c -> b c h w", h=H, w=W)

        # 后续处理：通道注意力 + 卷积
        y = self.ca(y) * y
        y = self.net_block2(y)

        # 残差相加，保证输入和输出形状相同
        return y + identity


class conv_block2(nn.Module):
    def __init__(self, in_ch, out_ch, padding=0):
        super(conv_block2, self).__init__()
        self.net_block1 = nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=padding),
                                        nn.BatchNorm2d(out_ch),
                                        nn.ReLU(inplace=True))
        self.ca1 = ChannelAttention(out_ch)
        self.net_block2 = nn.Sequential(nn.Conv2d(out_ch, out_ch, kernel_size=1, stride=1, padding=0),
                                        nn.BatchNorm2d(out_ch),
                                        nn.ReLU(inplace=True))
        self.net_block3 = nn.Sequential(nn.Conv2d(out_ch, out_ch, kernel_size=1, stride=1, padding=0),
                                        nn.BatchNorm2d(out_ch),
                                        nn.ReLU(inplace=True))
        self.ca2 = ChannelAttention(out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=1, padding=padding)

    def forward(self, x):
        y = self.net_block1(x)
        w_1 = self.ca1(y)
        y = y.mul(w_1)
        y = self.net_block2(y)
        w_2 = self.ca2(y)
        y = y.mul(w_2)
        y += self.conv1(x)

        return y
#
class conv_block2_ssm(nn.Module):
    def __init__(self, in_ch, out_ch, padding=0, ssm_ratio=2, d_state=16):
        """
        参数说明：
        in_ch: 输入通道数
        out_ch: 输出通道数（需与SSM的d_model对齐）
        ssm_ratio: SSM内部扩展比例（默认2）
        d_state: 状态空间维度（推荐设置为通道数的1/4~1/6）
        """
        super().__init__()

        # 原始卷积组件
        self.net_block1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, padding=padding),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # 集成SSM模块
        self.ssm = SSM(
            d_model=out_ch,  # 与卷积输出通道对齐
            ssm_ratio=ssm_ratio,  # 控制隐层扩展
            d_state=d_state,  # 状态空间维度
            dt_rank="auto",  # 自动计算时间步秩
            gaussian=False  # 不使用高斯初始化
        )

        # 后续处理模块
        self.ca1 = ChannelAttention(out_ch)
        self.net_block2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, padding=0),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.net_block3 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, padding=0),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.ca2 = ChannelAttention(out_ch)

        # 跳跃连接适配器
        self.skip_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, padding=padding)

    def forward(self, x):
        # 残差连接
        identity = self.skip_conv(x)

        # 主路径处理
        y = self.net_block1(x)  # [B, out_ch, H, W]

        # 形状适配SSM输入要求
        B, C, H, W = y.shape
        y_ssm = rearrange(y, "b c h w -> b (h w) c")  # [B, L, C]
        y_ssm = self.ssm(y_ssm)  # SSM处理
        y = rearrange(y_ssm, "b (h w) c -> b c h w", h=H, w=W)  # 恢复形状

        # 后续处理
        y = self.ca1(y) * y
        y = self.net_block2(y)
        y = self.net_block3(y)
        y = self.ca2(y) * y

        # 残差相加
        return y + identity

class conv_block3(nn.Module):
    def __init__(self, in_ch, out_ch, padding=0):
        super(conv_block3, self).__init__()
        self.net = nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=padding),
                                 nn.BatchNorm2d(out_ch),
                                 nn.Conv2d(out_ch, out_ch, kernel_size=1, stride=1, padding=padding),
                                 nn.BatchNorm2d(out_ch),
                                 nn.ReLU(inplace=True))

    def forward(self, x):
        y = self.net(x)

        return y


class conv11_block(nn.Module):
    def __init__(self, in_ch):
        super(conv11_block, self).__init__()
        self.net = nn.Sequential(nn.Conv2d(in_ch, 2*in_ch, kernel_size=1, stride=1, padding=0),
                                 nn.BatchNorm2d(2*in_ch),
                                 nn.ReLU(inplace=True),
                                 nn.Conv2d(2*in_ch, in_ch, kernel_size=1, stride=1, padding=0),
                                 nn.BatchNorm2d(in_ch),
                                 nn.ReLU(inplace=True))

    def forward(self, x):
        y = self.net(x)

        return y


class conv_block4(nn.Module):
    def __init__(self, in_ch, out_ch, padding=0):
        super(conv_block4, self).__init__()
        self.net_main = nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=padding),
                                      nn.BatchNorm2d(out_ch),
                                      nn.ReLU(inplace=True),
                                      nn.Conv2d(out_ch, 2 * out_ch, kernel_size=1, stride=1, padding=0),
                                      nn.BatchNorm2d(2*out_ch),
                                      nn.ReLU(inplace=True),
                                      nn.Conv2d(2 * out_ch, out_ch, kernel_size=1, stride=1, padding=0),
                                      nn.BatchNorm2d(out_ch))
        self.net_side = nn.Sequential(nn.Conv2d(out_ch, int(out_ch/15), kernel_size=3, stride=1, padding=0),
                                      nn.BatchNorm2d(int(out_ch/15)))
        self.conv = nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=padding),
                                  nn.BatchNorm2d(out_ch))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x_main, x_side):
        y_main = self.net_main(x_main)
        y = y_main + self.conv(x_main) - x_side
        y_side = self.net_side(y_main - x_side)
        y_side = torch.softmax(y_side, dim=1)

        return y, y_side


class conv_block4_ssm(nn.Module):
    def __init__(self, in_ch, out_ch, padding=0, ssm_ratio=2, d_state=16):
        """
        参数说明：
        in_ch: 输入通道数
        out_ch: 输出通道数（需与SSM的d_model对齐）
        padding: 卷积层填充大小
        ssm_ratio: SSM内部扩展比例（默认2）
        d_state: 状态空间维度（建议设置为通道数的1/4~1/6）
        """
        super().__init__()

        # 原始卷积模块，负责特征初步提取
        self.net_block1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, padding=padding),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # 集成SSM模块，对卷积特征进行时序处理
        self.ssm = SSM(
            d_model=out_ch,  # 与卷积输出通道对齐
            ssm_ratio=ssm_ratio,  # 控制内部扩展比例
            d_state=d_state,  # 状态空间维度
            dt_rank="auto",  # 自动计算时间步秩
            gaussian=False  # 不使用高斯初始化
        )

        # 通过通道注意力机制进一步增强特征表达
        self.ca1 = ChannelAttention(out_ch)

        # 主分支，模拟 conv_block4 中的主要处理流程
        self.net_main = nn.Sequential(
            nn.Conv2d(out_ch, out_ch * 2, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(out_ch * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(out_ch)
        )

        # 辅助分支，处理与主分支的差分
        self.net_side = nn.Sequential(
            nn.Conv2d(out_ch, out_ch // 15, kernel_size=3, stride=1, padding=0),
            nn.BatchNorm2d(out_ch // 15)
        )

        # 跳跃连接适配器，对输入进行降维对齐
        self.conv_skip = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=padding),
            nn.BatchNorm2d(out_ch)
        )

        # 输出前再一次应用通道注意力机制
        self.ca2 = ChannelAttention(out_ch)

        # 激活函数
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x_main, x_side):
        """
        输入：
        x_main: 主分支输入
        x_side: 侧边输入，用于辅助分支计算

        输出：
        y: 主分支输出（融合残差、SSM及注意力信息后的结果）
        y_side: 辅助分支输出（经过softmax归一化）
        """
        # 对主分支输入进行跳跃连接适配
        identity = self.conv_skip(x_main)

        # 主分支第一步：特征提取
        y = self.net_block1(x_main)  # y形状为 [B, out_ch, H, W]

        # 调整形状以适配SSM模块输入（将 [B, C, H, W] 转换为 [B, H*W, C]）
        B, C, H, W = y.shape
        y_ssm = rearrange(y, "b c h w -> b (h w) c")
        # SSM模块处理
        y_ssm = self.ssm(y_ssm)
        # 恢复为原来的形状 [B, C, H, W]
        y = rearrange(y_ssm, "b (h w) c -> b c h w", h=H, w=W)

        # 通过通道注意力机制加权
        y = self.ca1(y) * y

        # 主分支进一步处理
        y_main = self.net_main(y)

        # 根据原conv_block4的思路，整合主分支处理、跳跃连接和侧支信息：
        # 使用跳跃连接后的identity作为额外信息，与x_side作差分
        y = y_main + self.relu(identity) - x_side

        # 辅助分支处理：计算主分支与侧支之间的差异，并进行softmax归一化
        y_side = self.net_side(y_main - x_side)
        y_side = torch.softmax(y_side, dim=1)

        # 最后经过第二层通道注意力调整
        y = self.ca2(y) * y

        # 输出融合后的结果与辅助分支信息
        return y, y_side



