import torch
from torch import nn

from ..builder import ROTATED_BACKBONES
from .stripnet import StripNet


class SASCModule(nn.Module):
    def __init__(self, original_block, fusion='spatial'):
        super().__init__()
        if fusion not in ('spatial', 'mean'):
            raise ValueError("fusion must be 'spatial' or 'mean'")
        if (original_block.conv_spatial1.kernel_size != (1, 19) or
                original_block.conv_spatial2.kernel_size != (19, 1)):
            raise ValueError('SASCModule requires the original 1x19/19x1 path')
        self.fusion = fusion
        # Reuse modules, preserving both weights and checkpoint key names.
        self.conv0 = original_block.conv0
        self.conv_spatial1 = original_block.conv_spatial1
        self.conv_spatial2 = original_block.conv_spatial2
        self.conv1 = original_block.conv1
        dim = self.conv0.in_channels
        self.small_h = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.small_v = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)
        # 7 + (13 - 1) * 2 = 31 per axis, before the common 5x5.
        self.large_h = nn.Conv2d(
            dim, dim, (1, 13), padding=(0, 12), dilation=(1, 2), groups=dim)
        self.large_v = nn.Conv2d(
            dim, dim, (13, 1), padding=(12, 0), dilation=(2, 1), groups=dim)
        if fusion == 'spatial':
            self.scale_selector = nn.Conv2d(6, 3, 7, padding=3)
            self.reset_selector()

    def reset_selector(self):
        if self.fusion == 'spatial':
            nn.init.zeros_(self.scale_selector.weight)
            nn.init.zeros_(self.scale_selector.bias)

    def scale_features(self, x):
        local = self.conv0(x)
        small = self.small_v(self.small_h(local))
        medium = self.conv_spatial2(self.conv_spatial1(local))
        large = self.large_v(self.large_h(small))
        return small, medium, large

    def spatial_weights(self, features):
        descriptors = []
        for feature in features:
            descriptors.extend((
                feature.mean(dim=1, keepdim=True),
                feature.max(dim=1, keepdim=True)[0],
            ))
        logits = self.scale_selector(torch.cat(descriptors, dim=1))
        return torch.softmax(logits, dim=1)  # B,3,H,W; sum over scales is 1.

    def forward(self, x):
        features = self.scale_features(x)
        if self.fusion == 'mean':
            fused = (features[0] + features[1] + features[2]) / 3.0
        else:
            weights = self.spatial_weights(features)
            fused = sum(feature * weights[:, i:i + 1]
                        for i, feature in enumerate(features))
        return x * self.conv1(fused)


@ROTATED_BACKBONES.register_module()
class SASCNet(StripNet):
    def __init__(self, scale_stages=(3, 4), scale_fusion='spatial', **kwargs):
        stages = tuple(scale_stages)
        if scale_fusion not in ('spatial', 'mean'):
            raise ValueError("scale_fusion must be 'spatial' or 'mean'")
        super().__init__(**kwargs)
        if any(type(stage) is not int or not 1 <= stage <= self.num_stages
               for stage in stages):
            raise ValueError('scale_stages must contain valid 1-based stage indices')
        for stage in sorted(set(stages)):
            for block in getattr(self, 'block{}'.format(stage)):
                block.attn.spatial_gating_unit = SASCModule(
                    block.attn.spatial_gating_unit, fusion=scale_fusion)

    def init_weights(self):
        super().init_weights()
        for module in self.modules():
            if isinstance(module, SASCModule):
                module.reset_selector()
