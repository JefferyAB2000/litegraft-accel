"""Trainable DW -> PW projections. No extra activation between the two."""
import torch.nn as nn


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, bias=True):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride=stride,
            padding=padding, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, 1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


def make_conv(in_channels, out_channels, kernel_size, stride=1,
              padding=0, bias=True):
    # A 1x1 projection is already pointwise: do not add a depthwise layer.
    if kernel_size == 1:
        return nn.Conv2d(in_channels, out_channels, 1, stride=stride,
                         padding=padding, bias=bias)
    return SeparableConv2d(in_channels, out_channels, kernel_size,
                           stride=stride, padding=padding, bias=bias)
