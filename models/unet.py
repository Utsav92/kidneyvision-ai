"""One configurable U-Net for 2D, 2.5D (channels = slices) and 3D."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, dim, cin, cout, residual=False):
        super().__init__()
        Conv = nn.Conv2d if dim == 2 else nn.Conv3d
        Norm = nn.InstanceNorm2d if dim == 2 else nn.InstanceNorm3d
        self.body = nn.Sequential(
            Conv(cin, cout, 3, padding=1, bias=False), Norm(cout, affine=True), nn.LeakyReLU(0.01),
            Conv(cout, cout, 3, padding=1, bias=False), Norm(cout, affine=True))
        self.skip = Conv(cin, cout, 1, bias=False) if residual else None

    def forward(self, x):
        y = self.body(x)
        if self.skip is not None:
            y = y + self.skip(x)
        return F.leaky_relu(y, 0.01)


class AttentionGate(nn.Module):
    def __init__(self, dim, c):
        super().__init__()
        Conv = nn.Conv2d if dim == 2 else nn.Conv3d
        self.g, self.x, self.psi = Conv(c, c // 2, 1), Conv(c, c // 2, 1), Conv(c // 2, 1, 1)

    def forward(self, skip, up):
        return skip * torch.sigmoid(self.psi(F.relu(self.g(up) + self.x(skip))))


class SeparableUp3d(nn.Module):
    """3D learned upsampling as two 2D transposed convolutions (in-plane, then depth).
    ConvTranspose3d is not implemented on MPS; this uses only rank-4 ops that both
    MPS and Core ML support."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        sz, sy, sx = stride
        self.plane = nn.ConvTranspose2d(cin, cout, (sy, sx), stride=(sy, sx))
        self.depth = nn.ConvTranspose2d(cout, cout, (sz, 1), stride=(sz, 1)) if sz > 1 else None

    def forward(self, x):
        b, c, d, h, w = x.shape
        x = self.plane(x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w))
        c2, h2, w2 = x.shape[1:]
        x = x.reshape(b, d, c2, h2, w2).permute(0, 2, 1, 3, 4)
        if self.depth is None:
            return x
        x = self.depth(x.reshape(b, c2, d, h2 * w2))
        return x.reshape(b, c2, x.shape[2], h2, w2)


class UNet(nn.Module):
    def __init__(self, dim=2, in_ch=1, n_classes=4, channels=(32, 64, 128, 256, 320),
                 strides=None, residual=False, attention=False, dropout=0.1):
        super().__init__()
        Conv = nn.Conv2d if dim == 2 else nn.Conv3d
        strides = [tuple(s) for s in (strides or [(2,) * dim] * (len(channels) - 1))]
        self.stem = ConvBlock(dim, in_ch, channels[0], residual)
        self.down, self.enc, self.up, self.dec, self.gates = (nn.ModuleList() for _ in range(5))
        for i, s in enumerate(strides):
            self.down.append(Conv(channels[i], channels[i], s, stride=s))
            self.enc.append(ConvBlock(dim, channels[i], channels[i + 1], residual))
        for i in reversed(range(len(strides))):
            self.up.append(nn.ConvTranspose2d(channels[i + 1], channels[i], strides[i], stride=strides[i]) if dim == 2
                           else SeparableUp3d(channels[i + 1], channels[i], strides[i]))
            self.dec.append(ConvBlock(dim, 2 * channels[i], channels[i], residual))
            self.gates.append(AttentionGate(dim, channels[i]) if attention else nn.Identity())
        self.attention = attention
        self.drop = nn.Dropout(dropout)
        self.head = Conv(channels[0], n_classes, 1)

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for down, enc in zip(self.down, self.enc):
            skips.append(x)
            x = enc(down(x))
        x = self.drop(x)
        for up, dec, gate, s in zip(self.up, self.dec, self.gates, reversed(skips)):
            x = up(x)
            if self.attention:
                s = gate(s, x)
            x = dec(torch.cat([s, x], 1))
        return self.head(x)
