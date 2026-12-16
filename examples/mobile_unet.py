"""A network that is not LiteGRAFT: MobileNetV2-style inverted residuals,
ReLU6, a channel concat skip, bilinear upsampling and a 192-channel layer
(tiled into two commands). Compiles to the engine unchanged.

    python examples/mobile_unet.py [--out build/mobile_unet]
"""
import argparse
import sys
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import lgaccel  # noqa: E402


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride, expand):
        super().__init__()
        hid = cin * expand
        self.use_res = stride == 1 and cin == cout
        self.expand = nn.Sequential(nn.Conv2d(cin, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.ReLU6())
        self.dw = nn.Sequential(nn.Conv2d(hid, hid, 3, stride, 1, groups=hid, bias=False),
                                nn.BatchNorm2d(hid), nn.ReLU6())
        self.project = nn.Sequential(nn.Conv2d(hid, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.project(self.dw(self.expand(x)))
        return x + y if self.use_res else y


class MobileUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_dw = nn.Conv2d(3, 3, 3, 1, 1, groups=3)
        self.stem_pw = nn.Conv2d(3, 16, 1)
        self.stem_bn = nn.BatchNorm2d(16)
        self.b1 = InvertedResidual(16, 24, 2, 4)
        self.b2 = InvertedResidual(24, 24, 1, 4)
        self.b3 = InvertedResidual(24, 32, 2, 4)
        self.wide = nn.Sequential(nn.Conv2d(32, 192, 1), nn.BatchNorm2d(192), nn.ReLU())
        self.reduce = nn.Conv2d(192, 32, 1)
        self.head_dw = nn.Conv2d(56, 56, 3, 1, 1, groups=56)
        self.head_pw = nn.Conv2d(56, 8, 1)

    def forward(self, x):
        x = F.relu(self.stem_bn(self.stem_pw(self.stem_dw(x))))
        s1 = self.b2(self.b1(x))                       # 1/2, 24 ch
        y = self.reduce(self.wide(self.b3(s1)))        # 1/4, 32 ch
        y = F.interpolate(y, size=s1.shape[2:], mode='bilinear', align_corners=True)
        return self.head_pw(self.head_dw(torch.cat([s1, y], 1)))


def randomize_bn(m):
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.2, 0.2); mod.running_var.uniform_(0.5, 1.5)
            mod.weight.data.uniform_(0.6, 1.4); mod.bias.data.uniform_(-0.2, 0.2)
    return m


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='build/mobile_unet')
    a = ap.parse_args()
    torch.manual_seed(0)
    net = randomize_bn(MobileUNet()).eval()
    x = torch.randn(1, 3, 64, 192)
    calib = [(torch.randn(1, 3, 64, 192),) for _ in range(8)]
    cm = lgaccel.compile_module(net, (x,), calib_inputs=calib)
    print(cm.summary())
    with torch.no_grad():
        ref = net(x)
    y = cm.run(x)
    print(f'INT8 engine vs float PyTorch: rel. L2 error {float((y - ref).norm() / ref.norm()):.4f}, '
          f'cosine {float(F.cosine_similarity(y.flatten(), ref.flatten(), 0)):.5f}')
    cm.write(a.out, x)
    print(f'wrote {a.out}/prm.bin, arena_init.bin, manifest.json (run hls/tb/tb_full on it)')
