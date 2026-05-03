import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class DualBackbone(nn.Module):
    def __init__(self):
        super(DualBackbone, self).__init__()

        # === 1. CNN Stream: ConvNeXt-Femto ===
        self.cnn = timm.create_model(
            'convnext_femto',
            pretrained=True,
            features_only=True,
            out_indices=(3,)
        )
        self.cnn_channels = self.cnn.feature_info[-1]['num_chs']

        # === 2. Transformer Stream: PVT v2 b0 ===
        # 修改点：将 'mit_b0' 改为 'pvt_v2_b0'
        # PVT v2 是一个非常优秀的轻量级 Transformer，且你的环境支持它
        self.trans = timm.create_model(
            'pvt_v2_b0',
            pretrained=True,
            features_only=True,
            out_indices=(3,)
        )
        self.trans_channels = self.trans.feature_info[-1]['num_chs']

    def forward(self, x):
        # x: [Batch, 3, H, W]

        cnn_feat = self.cnn(x)[0]
        trans_feat = self.trans(x)[0]

        # 尺寸对齐 (防止 CNN 和 Transformer 下采样倍率不一致)
        if cnn_feat.shape[-2:] != trans_feat.shape[-2:]:
            trans_feat = F.interpolate(
                trans_feat,
                size=cnn_feat.shape[-2:],
                mode='bilinear',
                align_corners=False
            )

        return cnn_feat, trans_feat