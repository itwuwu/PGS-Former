import torch
import torch.nn as nn
import torch.nn.functional as F
from models.backbones import DualBackbone
from models.modules import ACmix
from models.advanced_modules import FrequencyFilter, PCM  # 导入新模块


class HybridWSSSNet(nn.Module):
    def __init__(self, num_classes=20):
        super(HybridWSSSNet, self).__init__()

        # 1. 骨干
        self.backbone = DualBackbone()
        common_dim = 512

        # 2. 投影层
        self.proj_cnn = nn.Conv2d(self.backbone.cnn_channels, common_dim, 1, bias=False)
        self.proj_trans = nn.Conv2d(self.backbone.trans_channels, common_dim, 1, bias=False)

        # === [升级 1] 频域增强 ===
        # CNN 偏纹理，给它加个高频滤镜
        self.fft_block = FrequencyFilter(common_dim)

        # 3. 融合 (ACmix)
        self.cmim = ACmix(in_planes=common_dim * 2, out_planes=common_dim)
        self.bn_fusion = nn.BatchNorm2d(common_dim)
        self.relu = nn.ReLU(inplace=True)

        # 4. CAM 头 (1x1 Conv)
        self.head = nn.Conv2d(common_dim, num_classes, 1)

        # === [升级 2] 亲和力模块 PCM ===
        # 用于 refine CAM
        self.pcm = PCM(in_channels=common_dim, reduction=4)

        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        # 1. 骨干提取
        f_cnn, f_trans = self.backbone(x)

        # 2. 投影
        f_cnn = self.proj_cnn(f_cnn)  # [B, 512, H/32, W/32]
        f_trans = self.proj_trans(f_trans)

        # 3. 频域增强 (让特征更鲁棒)
        f_cnn = self.fft_block(f_cnn)

        # 4. 融合
        f_cat = torch.cat([f_cnn, f_trans], dim=1)
        f_feat = self.cmim(f_cat)
        f_feat = self.relu(self.bn_fusion(f_feat))

        # 5. 生成 原始 CAM
        raw_cam = self.head(f_feat)

        # 6. 使用 PCM 优化 CAM (Self-Refinement)
        # 利用 f_feat 的相似度，把 raw_cam 推平
        refined_cam = self.pcm(f_feat, torch.sigmoid(raw_cam))

        # 7. 分类输出
        # 用优化后的 CAM 做 GAP
        logits = self.gap(refined_cam).view(refined_cam.size(0), -1)

        return {
            "cams": refined_cam,  # 直接返回优化后的
            "raw_cam": raw_cam,  # 保留原始的用于对比 Loss
            "logits": logits,
            "features": f_feat  # 返回特征用于后续 Loss
        }