"""Source-only models and image readout for the SpecBridge-X C lane."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def trainable_count(module):
    return sum(param.numel() for param in module.parameters() if param.requires_grad)


def stripe_readout(image, axis):
    """Differentiable version of the frozen pixel-center `read_codec` mapping."""
    if image.ndim != 4 or image.shape[1:] != (1, 256, 2048):
        raise ValueError("Expected the original one-channel 256 by 2048 stripe")
    rows = image[:, 0].mean(dim=1, dtype=torch.float64)
    pos = (torch.arange(len(axis), device=rows.device, dtype=torch.float64) + .5) * 2048 / len(axis) - .5
    left = pos.floor().long().clamp(0, 2047)
    right = (left + 1).clamp_max(2047)
    return (rows[:, left] + (rows[:, right] - rows[:, left]) * (pos - left).clamp(0, 1)).float()


def spectra_features(values, observed):
    """Masked relative intensity, observation flag and valid-adjacent slope."""
    values = values.masked_fill(~observed, 0.)
    adjacent = observed[:, 1:] & observed[:, :-1]
    slope = F.pad(((values[:, 1:] - values[:, :-1]) / 2.).masked_fill(~adjacent, 0.), (1, 0))
    return torch.stack((values, observed.to(values.dtype), slope), dim=1)


class Encoder1D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.stem = nn.Conv1d(3, channels, 5, padding=2)
        self.blocks = nn.ModuleList(nn.Conv1d(channels, channels, 5, dilation=d, padding=2 * d)
                                    for d in (1, 2, 4))

    def forward(self, ir, mask):
        visible = mask[:, None]
        state = F.gelu(self.stem(spectra_features(ir, mask))).masked_fill(~visible, 0.)
        for block in self.blocks:
            state = (state + F.gelu(block(state))).masked_fill(~visible, 0.)
        return state.sum(dim=-1) / visible.sum(dim=-1).clamp_min(1)


class SpectrumRenderer(nn.Module):
    """Sixteen nonnegative finite-grid Gaussian peaks and eight background knots."""

    def __init__(self, axis):
        super().__init__()
        axis = np.asarray(axis)
        if axis.shape != (625,) or not np.allclose(np.diff(axis), 2.):
            raise ValueError("Expected the frozen 625-point Raman axis")
        self.lower, self.upper = float(axis[0]), float(axis[-1])
        self.register_buffer("axis", torch.tensor(axis, dtype=torch.float32))
        self.register_buffer("anchor", torch.linspace(self.lower, self.upper, 16))
        self.projection = nn.Linear(32 + 256, 3 * 16 + 8)
        with torch.no_grad():
            self.projection.bias[16:32].fill_(-2.)
            self.projection.bias[-8:].fill_(-3.)

    def forward(self, features, latent):
        offset, raw_area, raw_sigma, background = self.projection(torch.cat((features, latent), dim=1)).split(
            (16, 16, 16, 8), dim=1)
        centers = (self.anchor + 80. * offset.tanh()).clamp(self.lower, self.upper)
        area = F.softplus(raw_area)
        sigma = 2. + 22. * raw_sigma.sigmoid()
        offset = (self.axis[None, None] - centers[:, :, None]) / sigma[:, :, None]
        gaussian = torch.softmax(-0.5 * offset.square(), dim=-1) / 2.
        baseline = F.interpolate(F.softplus(background)[:, None], size=len(self.axis),
                                 mode="linear", align_corners=True)[:, 0]
        return (area[:, :, None] * gaussian).sum(dim=1) + baseline


class LowRankMean(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_projection = nn.Linear(512, 4, bias=False)
        self.out_projection = nn.Linear(4, 256, bias=False)
        nn.init.zeros_(self.out_projection.weight)

    def forward(self, latent):
        return self.out_projection(self.in_projection(latent))


class PhysEvo(nn.Module):
    def __init__(self, base, raman_axis, gate_logit=-2.2):
        super().__init__()
        self.base = base.requires_grad_(False).eval() if base is not None else None
        self.encoder1d = Encoder1D(32)
        self.film = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 1024))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.lora = LowRankMean()
        self.renderer = SpectrumRenderer(raman_axis)
        self.gate = nn.Parameter(torch.tensor(float(gate_logit)))

    def train(self, mode=True):
        super().train(mode)
        if self.base is not None:
            self.base.eval()
        return self

    def forward(self, ir, mask, image, src_params, bypass=False):
        base = self.base
        if bypass:
            img = base(image, src_params)[0]
            return stripe_readout(img, self.renderer.axis)
        features = self.encoder1d(ir, mask)
        with torch.no_grad():
            x = image
            for convolution in (base.conv1, base.conv2, base.conv3, base.conv4):
                x = F.relu(convolution(x))
            hidden = F.relu(base.fc1(x.flatten(1))) + F.relu(base.fc1_seq(src_params))
        scale, bias = self.film(features).chunk(2, dim=1)
        hidden = hidden * (1. + scale) + bias
        mean = base.fc_mu_img(hidden) + self.lora(hidden)
        logvar = base.fc_logvar_img(hidden)
        latent = base.reparameterize(mean, logvar)
        img, auxiliary = base.decode(latent)
        draft = stripe_readout(img, self.renderer.axis)
        rendered = self.renderer(features, latent)
        gate = self.gate.sigmoid()
        return (1. - gate) * draft + gate * rendered, auxiliary, mean, logvar


class Pure1D(nn.Module):
    def __init__(self, channels, raman_axis):
        super().__init__()
        self.encoder1d = Encoder1D(channels)
        self.visual_features = nn.Linear(channels, 32)
        self.mean = nn.Linear(channels, 256)
        self.logvar = nn.Linear(channels, 256)
        self.renderer = SpectrumRenderer(raman_axis)
        self.auxiliary = nn.Linear(32 + 256, 2)

    def forward(self, ir, mask, image=None, src_params=None):
        state = self.encoder1d(ir, mask)
        features = F.gelu(self.visual_features(state))
        mean = self.mean(state)
        logvar = self.logvar(state)
        latent = mean + torch.exp(.5 * logvar) * torch.randn_like(mean)
        spectrum = self.renderer(features, latent)
        auxiliary = self.auxiliary(torch.cat((features, latent), dim=1))
        return spectrum, auxiliary, mean, logvar


def pure1d_channels(raman_axis):
    # Width selection uses architecture only. Preserve the caller's training RNG.
    with torch.random.fork_rng(devices=[]):
        budget = trainable_count(PhysEvo(None, raman_axis))
        width = min(range(8, 129), key=lambda w: abs(trainable_count(Pure1D(w, raman_axis)) - budget))
    return width, budget
