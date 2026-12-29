"""Overlapping patches and circular context, with the original checkpoint keys."""
from torch import nn


class TokenEmbedding(nn.Module):
    def __init__(self, width, channels):
        super().__init__()
        self.tokenConv = nn.Conv1d(width, channels, kernel_size=3, padding=1,
                                   padding_mode="circular", bias=False)
        nn.init.kaiming_normal_(self.tokenConv.weight, mode="fan_in",
                                nonlinearity="leaky_relu")

    def forward(self, patches):
        return self.tokenConv(patches.transpose(1, 2)).transpose(1, 2)


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, dropout):
        super().__init__()
        self.width = patch_len
        self.step = stride
        self.pad = nn.ReplicationPad1d((0, stride))
        self.value_embedding = TokenEmbedding(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        variables = x.size(1)
        patches = self.pad(x).unfold(-1, self.width, self.step).flatten(0, 1)
        return self.dropout(self.value_embedding(patches)), variables
