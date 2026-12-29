"""Reversible instance normalization used by the channel-independent forecast."""
import torch
from torch import nn


class Normalize(nn.Module):
    def __init__(self, num_features, affine=False):
        super().__init__()
        if affine:
            raise ValueError("SeleRT uses non-affine normalization")

    def forward(self, x, mode):
        if mode == "norm":
            self.mean = x.mean(dim=1, keepdim=True).detach()
            variance = x.var(dim=1, keepdim=True, unbiased=False)
            self.stdev = (variance + 1e-5).sqrt().detach()
            return (x - self.mean) / self.stdev
        if mode == "denorm":
            return x * self.stdev + self.mean
        raise ValueError(mode)
