"""Coarse -> middle -> fine recurrent update with separable projections."""
import torch
from torch import nn
from torch.nn import functional as F
from .separable_v2 import make_conv


class FlowHead(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=256, output_dim=2):
        super().__init__()
        self.conv1 = make_conv(input_dim, hidden_dim, 3, padding=1)
        self.conv2 = make_conv(hidden_dim, output_dim, 3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.conv2(self.relu(self.conv1(x)))


class ConvGRU(nn.Module):
    def __init__(self, hidden_dim, input_dim, kernel_size=3,
                 activation_tanh=torch.tanh, activation_sigmoid=torch.sigmoid):
        super().__init__()
        self.activation_tanh = activation_tanh
        self.activation_sigmoid = activation_sigmoid
        for gate in ('convz', 'convr', 'convq'):
            setattr(self, gate, make_conv(hidden_dim + input_dim, hidden_dim,
                                          kernel_size, padding=kernel_size // 2))

    def forward(self, h, cz, cr, cq, *x_list):
        x = torch.cat(x_list, dim=1)
        hx = torch.cat([h, x], dim=1)
        z = self.activation_sigmoid(self.convz(hx) + cz)
        r = self.activation_sigmoid(self.convr(hx) + cr)
        # Complete reset modulation before the candidate spatial projection.
        q = self.activation_tanh(self.convq(torch.cat([r * h, x], dim=1)) + cq)
        return (1.0 - z) * h + z * q


class BasicMotionEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.corr_levels = args.corr_levels
        self.corr_radius = args.corr_radius
        self.cor_planes = self.corr_levels * (2 * self.corr_radius + 1)
        branch_width = 48
        self.output_channels = 96
        self.convc1 = make_conv(self.cor_planes, branch_width, 1)
        self.convc2 = make_conv(branch_width, branch_width, 3, padding=1)
        self.convf1 = make_conv(2, branch_width, 7, padding=3)
        self.convf2 = make_conv(branch_width, branch_width, 3, padding=1)
        self.conv = make_conv(2 * branch_width, self.output_channels - 2, 3, padding=1)

    def forward(self, flow, corr):
        if corr.shape[1] != self.cor_planes:
            raise ValueError(f'Expected {self.cor_planes} correlation channels, got {corr.shape[1]}')
        cor = F.relu(self.convc2(F.relu(self.convc1(corr))))
        flo = F.relu(self.convf2(F.relu(self.convf1(flow))))
        learned = F.relu(self.conv(torch.cat([cor, flo], dim=1)))
        return torch.cat([learned, flow], dim=1)


def pool2x(x):
    return F.avg_pool2d(x, 3, stride=2, padding=1)


def pool4x(x):
    return F.avg_pool2d(x, 5, stride=4, padding=1)


def interp(x, dest):
    return F.interpolate(x, size=dest.shape[-2:], mode='bilinear', align_corners=True)


class BasicMultiUpdateBlock(nn.Module):
    def __init__(self, args, hidden_dims=None, activation_tanh=torch.tanh,
                 activation_sigmoid=torch.sigmoid):
        super().__init__()
        dims = list(args.hidden_dims if hidden_dims is None else hidden_dims)
        if len(dims) != 3 or args.n_gru_layers != 3:
            raise ValueError('This hardware-target training model uses three GRU scales.')
        self.n_gru_layers = args.n_gru_layers
        self.n_downsample = args.n_downsample
        self.encoder = BasicMotionEncoder(args)
        kwargs = dict(activation_tanh=activation_tanh,
                      activation_sigmoid=activation_sigmoid)
        self.gru32 = ConvGRU(dims[0], dims[1], **kwargs)
        self.gru16 = ConvGRU(dims[1], dims[0] + dims[2], **kwargs)
        self.gru08 = ConvGRU(dims[2], self.encoder.output_channels + dims[1], **kwargs)
        head_width = 96
        self.flow_head = FlowHead(dims[2], hidden_dim=head_width, output_dim=2)
        factor = 2 ** args.n_downsample
        self.mask = nn.Sequential(make_conv(dims[2], head_width, 3, padding=1),
                                  nn.ReLU(), make_conv(head_width, 9 * factor * factor, 1))

    def forward(self, net, inp, corr=None, flow=None, iter08=True,
                iter16=True, iter32=True, update=True):
        # Keep old tensors intact until each consumer has used them.
        net = list(net)
        if iter32:
            net[2] = self.gru32(net[2], *inp[2], pool2x(net[1]))
        if iter16:
            net[1] = self.gru16(net[1], *inp[1], pool2x(net[0]), interp(net[2], net[1]))
        if iter08:
            motion = self.encoder(flow, corr)
            net[0] = self.gru08(net[0], *inp[0], motion, interp(net[1], net[0]))
        if not update:
            return net
        return net, 0.25 * self.mask(net[0]), self.flow_head(net[0])
