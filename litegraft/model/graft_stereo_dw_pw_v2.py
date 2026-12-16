"""Compact LiteGRAFT training model with three recurrent scales."""
import torch
from torch import nn
from torch.nn import functional as F
from .extractor_dw_pw_v2 import BasicEncoder, MultiBasicEncoder
from .update_raft_stereo_dw_pw_v2 import BasicMultiUpdateBlock
from .corr_raft_stereo_dw_pw_v2 import CorrBlock1D
from .separable_v2 import make_conv
from .configuration_v2 import load_model_config


def weighted_upsample_bmm(patches_flat, mask, H, W, factor, D):
    n = patches_flat.shape[0]
    patches = patches_flat.reshape(n, D, 9, H * W)
    weights = mask.reshape(n, 9, factor * factor, H * W).softmax(dim=1)
    # Keep component and neighbor axes separate before flattening pixels.
    p = patches.permute(0, 3, 1, 2).contiguous().reshape(n * H * W, D, 9)
    m = weights.permute(0, 3, 1, 2).contiguous().reshape(n * H * W, 9, factor * factor)
    result = torch.bmm(p, m).reshape(n, H, W, D, factor, factor)
    return result.permute(0, 3, 1, 4, 2, 5).contiguous().reshape(n, D, H * factor, W * factor)


class GRAFTStereoSimple(nn.Module):
    def __init__(self, args):
        super().__init__()
        args = load_model_config(args)
        self.args = args
        expected = dict(corr_levels=2, corr_radius=4, n_gru_layers=3,
                        n_downsample=2, activation_tanh='hardtanh',
                        activation_sigmoid='hard_sigmoid',
                        fnet_norm='batch', cnet_norm='batch', corr_implementation='reg')
        mismatches = [f'{name}: got {getattr(args, name, None)!r}, expected {value!r}'
                      for name, value in expected.items() if getattr(args, name, None) != value]
        if mismatches:
            raise ValueError('Configuration does not match the selected hardware target:\n  ' + '\n  '.join(mismatches))
        # Accept the original YAML unchanged. V2 uses its own fixed state widths.
        legacy_dims = list(getattr(args, 'hidden_dims', [40, 40, 40]))
        if legacy_dims not in ([64, 64, 64], [40, 40, 40]):
            raise ValueError('V2 accepts legacy [64,64,64] or V2 [40,40,40] hidden_dims.')
        args.hidden_dims = [40, 40, 40]
        self.activation_tanh = nn.Hardtanh()
        self.activation_sigmoid = nn.Hardsigmoid()
        self.fnet = BasicEncoder(input_dim=3, output_dim=64, norm_fn=args.fnet_norm,
                                 downsample=args.n_downsample)
        self.context_dims = list(args.hidden_dims)
        self.cnet = MultiBasicEncoder(output_dim=[args.hidden_dims, self.context_dims],
                                      norm_fn=args.cnet_norm, downsample=args.n_downsample)
        for name in ('z_convs', 'r_convs', 'q_convs'):
            setattr(self, name, nn.ModuleList([
                make_conv(self.context_dims[i], args.hidden_dims[i], 3, padding=1)
                for i in range(3)]))
        self.update_block = BasicMultiUpdateBlock(
            args, hidden_dims=args.hidden_dims, activation_tanh=self.activation_tanh,
            activation_sigmoid=self.activation_sigmoid)
        # Fixed neighborhood selection is not a learned separable projection.
        kernels = torch.eye(9).reshape(9, 1, 3, 3).repeat(2, 1, 1, 1)
        self.register_buffer('flow_kernel', kernels, persistent=False)

    @classmethod
    def from_yaml(cls, path):
        return cls(path)

    def freeze_bn(self):
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()

    def unfold3x3_vitis(self, x):
        n, c, h, w = x.shape
        if c != 2:
            raise ValueError('This reference uses two displacement components.')
        patches = F.conv2d(x, self.flow_kernel.to(dtype=x.dtype), padding=1, groups=2)
        return patches.reshape(n, c * 9, h * w)

    def upsample_flow(self, flow, mask):
        n, d, h, w = flow.shape
        factor = 2 ** self.args.n_downsample
        if tuple(mask.shape) != (n, 9 * factor * factor, h, w):
            raise ValueError('Upsampling mask shape does not match the displacement.')
        return weighted_upsample_bmm(self.unfold3x3_vitis(flow * factor),
                                     mask, h, w, factor, d)

    def forward(self, image1, image2, iters=3, flow_hint_ipfilled=None,
                valid_hint_ipfilled=None, test_mode=False,
                eval_every_iter=False, late_hint=None):
        if image1.shape != image2.shape or image1.ndim != 4 or image1.shape[1] != 3:
            raise ValueError('Expected matching [B,3,H,W] stereo images.')
        b, _, h, w = image1.shape
        if h % 4 or w % 4 or h < 16 or w < 16:
            raise ValueError('Use H,W divisible by four, at least 16.')
        if not isinstance(iters, int) or iters < 1:
            raise ValueError('iters must be a positive integer.')
        # Match the supplied training top: inputs are RGB values in [0,255].
        left = (2 * (image1.float() / 255.0) - 1).contiguous()
        right = (2 * (image2.float() / 255.0) - 1).contiguous()
        context = self.cnet(left, num_layers=3)
        states = [self.activation_tanh(scale[0]) for scale in context]
        context_inputs = [F.relu(scale[1]) for scale in context]
        # Explicit semantic order: ConvGRU(h, cz, cr, cq, ...).
        conditioning = [[self.z_convs[i](x), self.r_convs[i](x), self.q_convs[i](x)]
                        for i, x in enumerate(context_inputs)]
        f1, f2 = self.fnet(left), self.fnet(right)
        fh, fw = f1.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(fh, device=f1.device, dtype=f1.dtype),
                                torch.arange(fw, device=f1.device, dtype=f1.dtype), indexing='ij')
        origin = torch.stack([xx, yy]).unsqueeze(0).repeat(b, 1, 1, 1)
        coords = origin.clone()
        if late_hint == 'ipfilled':
            if flow_hint_ipfilled is None or tuple(flow_hint_ipfilled.shape) != (b, 2, h, w):
                raise ValueError('ipfilled guidance requires a [B,2,H,W] prefilled hint.')
            # The hint is already filled; sparse validity must not erase its filled values.
            hint = F.interpolate(flow_hint_ipfilled.to(f1), size=(fh, fw), mode='nearest') / 4
            coords = coords + hint
        elif late_hint is not None:
            raise ValueError(f'Unsupported late_hint={late_hint!r}')
        # Construct once and reuse the pyramid across all recurrent iterations.
        corr = CorrBlock1D(f1, f2, num_levels=2, radius=4,
                           normalize=getattr(self.args, 'corr_normalize', False))
        predictions = []
        for _ in range(iters):
            coords = coords.detach()
            states, mask, delta = self.update_block(states, conditioning,
                                                    corr(coords), coords - origin)
            delta = torch.cat([delta[:, :1], torch.zeros_like(delta[:, 1:2])], dim=1)
            coords = coords + delta
            full = self.upsample_flow(coords - origin, mask)[:, :1].contiguous()
            predictions.append(full)
        if test_mode:
            return coords - origin, predictions[-1], predictions, None, None, None
        return predictions, None, None
