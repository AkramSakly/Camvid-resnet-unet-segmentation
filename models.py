# models.py
# Our approach merges ResNet and U-Net: a residual encoder (ResNet idea) and a decoder
# with skip connections (U-Net idea). We use two versions of this idea:
#   1) RSNet          - our own small ResNet-U-Net written from scratch
#                       (residual blocks + SE attention + dilated context module),
#                       trained from random weights
#   2) ResNet34-UNet  - the standard U-Net with a ResNet-34 encoder pretrained on ImageNet
#                       (from the segmentation_models_pytorch library)

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import NUM_CLASSES


def conv_bn_relu(c_in, c_out, kernel=3, stride=1, dilation=1):
    padding = dilation * (kernel // 2)
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride, padding=padding, dilation=dilation, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True))


class SE(nn.Module):
    """Squeeze-and-Excitation: learns one weight (0..1) per channel and multiplies the channels by it."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),                               # squeeze: one value per channel
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid())                                          # excitation: weights between 0 and 1

    def forward(self, x):
        return x * self.fc(x)


class ResBlock(nn.Module):
    """Residual block: conv-bn-relu -> conv-bn -> SE, then + shortcut and relu."""
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(c_out)
        self.se = SE(c_out)
        if stride == 1 and c_in == c_out:
            self.short = nn.Identity()
        else:   # 1x1 conv so that the shortcut has the same shape as the output
            self.short = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.se(self.b2(self.c2(y)))
        return F.relu(y + self.short(x), inplace=True)


class ContextModule(nn.Module):
    """Parallel convolutions with dilation 1, 2, 4, 8 + global pooling, then fused with a 1x1 conv.
    Gives a large receptive field (more context) without reducing the resolution."""
    def __init__(self, c_in, c_out):
        super().__init__()
        b = c_out // 2
        self.branches = nn.ModuleList([
            conv_bn_relu(c_in, b, kernel=1),
            conv_bn_relu(c_in, b, kernel=3, dilation=2),
            conv_bn_relu(c_in, b, kernel=3, dilation=4),
            conv_bn_relu(c_in, b, kernel=3, dilation=8)])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c_in, b, 1, bias=False), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(conv_bn_relu(5 * b, c_out, kernel=1), nn.Dropout2d(0.1))

    def forward(self, x):
        feats = [branch(x) for branch in self.branches]
        feats.append(self.pool(x).expand(-1, -1, x.shape[2], x.shape[3]))   # global info copied everywhere
        return self.fuse(torch.cat(feats, dim=1))


class Up(nn.Module):
    """Decoder step: upsample x2, concatenate the skip connection from the encoder, 2 convolutions."""
    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.conv = nn.Sequential(conv_bn_relu(c_in + c_skip, c_out), conv_bn_relu(c_out, c_out))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class RSNet(nn.Module):
    """Residual SE U-Net: ResNet-style encoder, context module at the bottom, U-Net-style decoder."""
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # encoder                                                                    resolution
        self.stem = nn.Sequential(conv_bn_relu(3, 32, stride=2), conv_bn_relu(32, 32))     # 1/2
        self.enc1 = nn.Sequential(ResBlock(32, 64, 2), ResBlock(64, 64))                    # 1/4
        self.enc2 = nn.Sequential(ResBlock(64, 128, 2), ResBlock(128, 128))                 # 1/8
        self.enc3 = nn.Sequential(ResBlock(128, 256, 2), ResBlock(256, 256), ResBlock(256, 256))  # 1/16
        # bottleneck
        self.context = ContextModule(256, 128)
        # decoder (with skip connections)
        self.up2 = Up(128, 128, 96)     # 1/8
        self.up1 = Up(96, 64, 64)       # 1/4
        self.up0 = Up(64, 32, 32)       # 1/2
        self.head = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(32, num_classes, 1))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.context(self.enc3(s2))
        d = self.up2(s3, s2)
        d = self.up1(d, s1)
        d = self.up0(d, s0)
        out = self.head(d)
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)   # back to full size


def build_model(name, pretrained=True):
    """name = 'rsnet' or 'unet_r34'."""
    if name == "rsnet":
        return RSNet()
    if name == "unet_r34":
        import segmentation_models_pytorch as smp
        weights = "imagenet" if pretrained else None    # no need to download weights when we load our checkpoint
        return smp.Unet("resnet34", encoder_weights=weights, classes=NUM_CLASSES)
    raise ValueError("unknown model: " + name)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
