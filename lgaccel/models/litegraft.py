"""LiteGRAFT v2 building blocks as reusable PyTorch modules.

Taken unchanged from the LiteGRAFT v2 reference code (core/separable_v2.py
and core/extractor_dw_pw_v2.py): the separable DW->PW convolution, the
residual block, the matching encoder (BasicEncoder) and the multi-scale
context encoder (MultiBasicEncoder). With norm_fn="batch" (or "none") every
layer maps onto the lg_accel engine, so these modules can be reused in new
networks and compiled with ``lgaccel.compile_module``.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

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

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class ResidualBlock(nn.Module):
    def __init__(self, in_planes, planes, norm_fn="group", kernel_size=3, stride=1, padding=1, relu_inplace=True):
        super(ResidualBlock, self).__init__()

        self.conv1 = make_conv(
            in_planes, planes, kernel_size=kernel_size, padding=padding, stride=stride
        )
        self.conv2 = make_conv(planes, planes, kernel_size=kernel_size, padding=padding)
        self.relu = nn.ReLU(inplace=relu_inplace)

        num_groups = planes // 8

        if norm_fn == "group":
            self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=planes)
            self.norm2 = nn.GroupNorm(num_groups=num_groups, num_channels=planes)
            if not (stride == 1 and in_planes == planes):
                self.norm3 = nn.GroupNorm(num_groups=num_groups, num_channels=planes)

        elif norm_fn == "batch":
            self.norm1 = nn.BatchNorm2d(planes)
            self.norm2 = nn.BatchNorm2d(planes)
            if not (stride == 1 and in_planes == planes):
                self.norm3 = nn.BatchNorm2d(planes)

        elif norm_fn == "instance":
            self.norm1 = nn.InstanceNorm2d(planes)
            self.norm2 = nn.InstanceNorm2d(planes)
            if not (stride == 1 and in_planes == planes):
                self.norm3 = nn.InstanceNorm2d(planes)
        
        elif norm_fn == "layer":
            self.norm1 = LayerNorm(planes, eps=1e-6)
            self.norm2 = LayerNorm(planes, eps=1e-6)
            if not (stride == 1 and in_planes == planes):
                self.norm3 = LayerNorm(planes, eps=1e-6)

        elif norm_fn == "none":
            self.norm1 = nn.Sequential()
            self.norm2 = nn.Sequential()
            if not (stride == 1 and in_planes == planes):
                self.norm3 = nn.Sequential()

        if stride == 1 and in_planes == planes:
            self.downsample = None

        else:
            self.downsample = nn.Sequential(
                make_conv(in_planes, planes, kernel_size=1, stride=stride), self.norm3
            )

    def forward(self, x):
        y = x
        y = self.conv1(y)
        y = self.norm1(y)
        y = self.relu(y)
        y = self.conv2(y)
        y = self.norm2(y)
        y = self.relu(y)

        if self.downsample is not None:
            x = self.downsample(x)

        return self.relu(x + y)

class BasicEncoder(nn.Module):
    def __init__(self, input_dim=3, output_dim=64, norm_fn="batch", dropout=0.0, downsample=3):
        super(BasicEncoder, self).__init__()
        self.norm_fn = norm_fn
        self.downsample = downsample

        stem_width = 8

        if self.norm_fn == "group":
            num_groups = max(1, stem_width // 8)
            self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=stem_width)

        elif self.norm_fn == "batch":
            self.norm1 = nn.BatchNorm2d(stem_width)

        elif self.norm_fn == "instance":
            self.norm1 = nn.InstanceNorm2d(stem_width)

        elif self.norm_fn == "layer":
            self.norm1 = LayerNorm(stem_width, eps=1e-6)

        elif self.norm_fn == "none":
            self.norm1 = nn.Sequential()

        # stem: 3 -> 8
        self.conv1 = make_conv(
            input_dim, stem_width, kernel_size=7,
            stride=1 + (downsample > 2), padding=3
        )
        self.relu1 = nn.ReLU(inplace=True)

        # trunk: 8 -> 8 -> 16 -> 32
        self.in_planes = stem_width
        self.layer1 = self._make_layer(8, stride=1)
        self.layer2 = self._make_layer(16, stride=1 + (downsample > 1))
        self.layer3 = self._make_layer(32, stride=1 + (downsample > 0))

        # final projection: 32 -> 64
        self.conv2 = make_conv(32, output_dim, kernel_size=1)

        self.dropout = None
        if dropout > 0:
            self.dropout = nn.Dropout2d(p=dropout)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _make_layer(self, dim, stride=1):
        layer1 = ResidualBlock(self.in_planes, dim, self.norm_fn, stride=stride)
        layer2 = ResidualBlock(dim, dim, self.norm_fn, stride=1)
        layers = (layer1, layer2)

        self.in_planes = dim
        return nn.Sequential(*layers)

    def forward(self, x, dual_inp=False):

        is_list = isinstance(x, tuple) or isinstance(x, list)
        if is_list:
            batch_dim = x[0].shape[0]
            x = torch.cat(x, dim=0)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.conv2(x)

        if self.training and self.dropout is not None:
            x = self.dropout(x)

        if is_list:
            x = x.split(split_size=batch_dim, dim=0)

        return x

class MultiBasicEncoder(nn.Module):
    def __init__(self, output_dim, input_dim=3, norm_fn="batch", dropout=0.0, downsample=3):
        super(MultiBasicEncoder, self).__init__()
        self.norm_fn = norm_fn
        self.downsample = downsample

        stem_width = 24
        c1, c2, c3, c4, c5 = 24, 32, 40, 48, 48

        if self.norm_fn == "group":
            num_groups = max(1, stem_width // 8)
            self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=stem_width)

        elif self.norm_fn == "batch":
            self.norm1 = nn.BatchNorm2d(stem_width)

        elif self.norm_fn == "instance":
            self.norm1 = nn.InstanceNorm2d(stem_width)

        elif self.norm_fn == "layer":
            self.norm1 = LayerNorm(stem_width, eps=1e-6)

        elif self.norm_fn == "none":
            self.norm1 = nn.Sequential()

        self.conv1 = make_conv(
            input_dim, stem_width, kernel_size=7,
            stride=1 + (downsample > 2), padding=3
        )
        self.relu1 = nn.ReLU(inplace=True)

        self.in_planes = stem_width
        self.layer1 = self._make_layer(c1, stride=1)
        self.layer2 = self._make_layer(c2, stride=1 + (downsample > 1))
        self.layer3 = self._make_layer(c3, stride=1 + (downsample > 0))
        self.layer4 = self._make_layer(c4, stride=2)
        self.layer5 = self._make_layer(c5, stride=2)

        self.outputs08 = nn.ModuleList(
            make_conv(c3, dims[2], 3, padding=1) for dims in output_dim
        )
        self.outputs16 = nn.ModuleList(
            make_conv(c4, dims[1], 3, padding=1) for dims in output_dim
        )
        self.outputs32 = nn.ModuleList(
            make_conv(c5, dims[0], 3, padding=1) for dims in output_dim
        )

        if dropout > 0:
            self.dropout = nn.Dropout2d(p=dropout)
        else:
            self.dropout = None

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _make_layer(self, dim, stride=1):
        transition = ResidualBlock(self.in_planes, dim, self.norm_fn, stride=stride)
        self.in_planes = dim
        return transition

    def forward(self, x, dual_inp=False, num_layers=3):

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        if dual_inp:
            v = x
            x = x[: (x.shape[0] // 2)]

        outputs08 = [f(x) for f in self.outputs08]
        if num_layers == 1:
            return (outputs08, v) if dual_inp else (outputs08,)

        y = self.layer4(x)
        outputs16 = [f(y) for f in self.outputs16]

        if num_layers == 2:
            return (outputs08, outputs16, v) if dual_inp else (outputs08, outputs16)

        z = self.layer5(y)
        outputs32 = [f(z) for f in self.outputs32]

        return (
            (outputs08, outputs16, outputs32, v)
            if dual_inp
            else (outputs08, outputs16, outputs32)
        )