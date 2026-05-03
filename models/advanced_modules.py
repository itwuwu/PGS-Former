import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. 频域解耦模块 (Frequency Decoupling)
# ==========================================
class FrequencyFilter(nn.Module):
    """
    利用 FFT (快速傅里叶变换) 将特征分离为高频和低频。
    低频 = 形状/整体结构 (适合 Transformer)
    高频 = 边缘/纹理细节 (适合 CNN)
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        # 可学习的频域掩膜参数
        self.w = nn.Parameter(torch.ones(dim, 1, 1), requires_grad=True)

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape

        # 1. 转到频域 (FFT)
        # rfft2 输出: [B, C, H, W/2+1, 2] (复数)
        x_fft = torch.fft.rfft2(x, norm='backward')

        # 2. 提取幅度谱和相位谱
        mag = torch.abs(x_fft)
        pha = torch.angle(x_fft)

        # 3. 简单的低通/高通滤波 (通过学习权重调整)
        # 这里我们简单做，让网络自己学哪些频率重要
        # 把中心点(低频)移到中间比较好处理，但 PyTorch rfft 不需要 shift

        # 简单策略：增加一个可学习的加权
        # 为了显存，我们只对通道加权，不对空间加权过于复杂
        x_fft = x_fft * self.w

        # 4. 转回空域 (iFFT)
        x_new = torch.fft.irfft2(x_fft, s=(H, W), norm='backward')

        return x + x_new  # 残差连接


# ==========================================
# 2. 像素相关性模块 (PCM - Affinity)
# ==========================================
class PCM(nn.Module):
    """
    Pixel Correlation Module (来自 SEAM 论文)
    计算特征的相似度，平滑 CAM。
    """

    def __init__(self, in_channels, reduction=4):
        super().__init__()
        self.in_channels = in_channels
        # 1x1 卷积压缩特征，减少显存占用
        self.conv = nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, cam):
        """
        x: 特征图 [B, C, H, W]
        cam: 原始 CAM [B, N_Class, H, W]
        """
        B, C, H, W = x.shape

        # 1. 嵌入特征
        feat = self.conv(x)
        feat = self.relu(feat)

        # 2. Reshape 准备计算相似度
        # [B, C_red, N] (N=H*W)
        feat = feat.view(B, -1, H * W)

        # 3. 归一化 (为了计算余弦相似度)
        feat = F.normalize(feat, dim=1)

        # 4. 计算亲和力矩阵 (Affinity Matrix) [B, N, N]
        # ⚠️注意：对于 512x512，N*N 会爆显存！
        # 这里的 x 和 cam 必须是下采样过的 (例如 32x32 或 64x64)
        affinity = torch.bmm(feat.transpose(1, 2), feat)

        # 过滤负相关，只保留正相关
        affinity = F.relu(affinity)

        # 归一化行和 (Row Normalize)
        affinity = affinity / (torch.sum(affinity, dim=-1, keepdim=True) + 1e-7)

        # 5. 利用亲和力平滑 CAM
        # cam_flat: [B, N_Class, N]
        cam_flat = cam.view(B, cam.size(1), H * W)

        # refined_cam = cam * affinity
        refined_cam = torch.bmm(cam_flat, affinity)

        return refined_cam.view(B, cam.size(1), H, W)