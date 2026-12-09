"""Query-conditional residual estimates for the three signed atomic effects."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class GatedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32)
        self.expand = nn.Linear(32, 64)
        self.project = nn.Linear(32, 32)

    def forward(self, x):
        value, gate = self.expand(self.norm(x)).chunk(2, dim=-1)
        return x + self.project(F.silu(value) * torch.sigmoid(gate))


class SpectralTokens(nn.Module):
    """Require a completely observed kernel footprint, and pool at fixed grid bins."""
    def __init__(self):
        super().__init__()
        self.filters = nn.ModuleList([nn.Conv1d(1, 8, k, padding=k//2) for k in (3, 9, 17)])
        self.project = nn.Linear(24, 16)
        bins = torch.arange(1814) * 40 // 1814
        self.register_buffer("pool", F.one_hot(bins, 40).float())
        pos = torch.arange(40)[:, None] + .5
        phase = pos * torch.exp(torch.arange(0, 16, 2) * (-math.log(10000.) / 16))
        self.register_buffer("position", torch.stack([phase.sin(), phase.cos()], dim=-1).reshape(40, 16))

    def forward(self, spectra):
        x, mask = spectra[:, :1], spectra[:, 1:2]
        x = torch.where(mask.bool(), x, 0.)
        channels = []
        valid_tokens = None
        for conv in self.filters:
            k = conv.kernel_size[0]
            valid = F.conv1d(mask, mask.new_ones(1, 1, k), padding=k//2) == k
            n = valid.float() @ self.pool
            values = F.gelu(conv(x)) * valid
            channels.append((values @ self.pool) / n.clamp_min(1.))
            valid_tokens = n[:, 0] > 0 if valid_tokens is None else valid_tokens | (n[:, 0] > 0)
        tokens = self.project(torch.cat(channels, dim=1).transpose(1, 2)) + self.position
        return tokens * valid_tokens.unsqueeze(-1), valid_tokens


class ActionNetwork(nn.Module):
    def __init__(self, architecture, query="full", harmonic=True):
        super().__init__()
        if query not in ("full", "none"):
            raise ValueError(query)
        self.architecture, self.query, self.harmonic = architecture, query, harmonic
        if architecture == "PhyPeak-Net":
            self.readout = nn.Sequential(nn.Linear(64, 32), GatedBlock(), GatedBlock(), nn.Linear(32, 3))
            assert sum(p.numel() for p in self.parameters()) < 15000
        elif architecture == "PeakAct-Attn":
            self.tokens = SpectralTokens()
            self.query_token = nn.Linear(64, 16)
            self.source = nn.Parameter(torch.zeros(2, 1, 16))
            self.attention = nn.MultiheadAttention(16, 4, batch_first=True)
            self.readout = nn.Sequential(nn.Linear(80, 32), GatedBlock(), nn.Linear(32, 3))
        elif architecture == "linear":
            self.readout = nn.Linear(64, 3)
        elif architecture != "prior":
            raise ValueError(architecture)

    def forward(self, features, valid, query_ir, donor_ir):
        if not self.harmonic or self.query == "none":
            features = features.clone()
            features[..., 48:62] = 0.
        if self.query == "none":
            features[..., 20:24] = 0.
            features[..., 28:48] = 0.
            query_ir = torch.stack((torch.zeros_like(query_ir[:, 0]), query_ir[:, 1]), dim=1)
        if self.architecture == "prior":
            return features.new_zeros((*features.shape[:2], 3))
        if self.architecture == "PeakAct-Attn":
            n = len(query_ir)
            tokens, visible = self.tokens(torch.cat((query_ir, donor_ir), dim=0))
            q, d = tokens[:n] + self.source[0], tokens[n:] + self.source[1]
            sequence = torch.cat((q, d), dim=1)
            observed = torch.cat((visible[:n], visible[n:]), dim=1)
            empty = ~observed.any(dim=1)
            # A zero sentinel avoids softmax(-inf,...,-inf) on an all-masked spectrum.
            sentinel = torch.zeros_like(sequence[:, :1])
            sequence = torch.cat((sequence, sentinel), dim=1)
            observed = torch.cat((observed, empty[:, None]), dim=1)
            context = self.attention(self.query_token(features), sequence, sequence,
                                     key_padding_mask=~observed, need_weights=False)[0]
            context = context.masked_fill(empty[:, None, None], 0.)
            features = torch.cat((features, context), dim=-1)
        return self.readout(features).masked_fill(~valid[..., None], 0.)
