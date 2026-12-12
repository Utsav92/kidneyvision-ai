"""Experiment registry. `patch` is (z, y, x); for 2D/2.5D z is the slice count."""
import torch
import torch.nn as nn

from models.unet import ConvBlock, UNet

S3 = [(1, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)]
_2D = dict(dim=2, patch=(1, 256, 256), batch=12, steps=6000)
# 64x128x128 exceeded the ~7 GB MPS budget on this shared 24 GB machine, hence the smaller patch and width
_3D = dict(dim=3, patch=(48, 96, 96), batch=2, steps=6000)

EXPERIMENTS = {
    "unet2d": dict(_2D, arch="unet"),
    "attn_unet2d": dict(_2D, arch="attention"),
    "resnet34_unet2d": dict(_2D, arch="resnet34"),
    "unet25d_3": dict(_2D, arch="unet", patch=(3, 256, 256)),
    "unet25d_5": dict(_2D, arch="unet", patch=(5, 256, 256)),
    "unet2d_diceonly": dict(_2D, arch="unet", loss="dice"),
    "unet2d_uniform": dict(_2D, arch="unet", fg_prob=0.0),
    "unet3d": dict(_3D, arch="unet3d"),
    "swinunetr": dict(_3D, arch="swinunetr", patch=(64, 96, 96), batch=1),
    # stage 2 of the two-stage pipeline: every training patch is centred on kidney/mass voxels
    "unet3d_roi": dict(_3D, arch="unet3d", fg_prob=1.0),
}


class ResNetUNet(nn.Module):
    """U-Net decoder on a torchvision ResNet-34 encoder (ImageNet weights for training)."""
    def __init__(self, in_ch, pretrained=True):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34
        r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        conv = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            conv.weight.copy_(r.conv1.weight.mean(1, keepdim=True).repeat(1, in_ch, 1, 1) / in_ch)
        self.stem = nn.Sequential(conv, r.bn1, r.relu)
        self.pool = r.maxpool
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.up = nn.ModuleList([nn.ConvTranspose2d(a, b, 2, 2) for a, b in ((512, 256), (256, 128), (128, 64), (64, 64))])
        self.dec = nn.ModuleList([ConvBlock(2, 2 * c, c) for c in (256, 128, 64, 64)])
        self.final_up = nn.ConvTranspose2d(64, 32, 2, 2)
        self.head = nn.Sequential(ConvBlock(2, 32 + in_ch, 32), nn.Conv2d(32, 4, 1))

    def forward(self, x):
        inp = x
        x = self.stem(x)
        skips = [x]
        x = self.pool(x)
        for layer in self.layers:
            x = layer(x)
            skips.append(x)
        x = skips.pop()
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([s, up(x)], 1))
        return self.head(torch.cat([self.final_up(x), inp], 1))


def build(name, pretrained=False):
    c = EXPERIMENTS[name]
    in_ch = c["patch"][0] if c["dim"] == 2 else 1
    a = c["arch"]
    if a == "unet":
        return UNet(2, in_ch)
    if a == "attention":
        return UNet(2, in_ch, attention=True)
    if a == "resnet34":
        return ResNetUNet(in_ch, pretrained)
    if a == "unet3d":
        return UNet(3, 1, channels=(24, 48, 96, 192, 240), strides=S3, residual=True)
    if a == "swinunetr":
        from monai.networks.nets import SwinUNETR
        return SwinUNETR(in_channels=1, out_channels=4, feature_size=12, spatial_dims=3, use_checkpoint=False)
    raise ValueError(a)
