"""Secondary structure prediction with checkpoint-compatible parameter names."""
from collections import OrderedDict

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            64, 64, 3, padding=dilation, dilation=dilation, bias=False
        )

    def forward(self, x):
        out = self.conv1(self.relu1(self.bn1(x)))
        out = self.conv2(self.relu2(out))
        return out + x


class ContactHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.pre_reduction = nn.Linear(hidden_size, 128)
        self.proj = nn.Sequential(OrderedDict([
            ('first', nn.Sequential(nn.Conv2d(256, 64, 1))),
            ('resnet', nn.Sequential(*[
                ResidualBlock(2 ** (i % 3)) for i in range(32)
            ])),
            ('final', nn.Conv2d(64, 1, 3, padding=1)),
        ]))

    def forward(self, embeddings):
        embeddings = self.pre_reduction(embeddings)
        batch, length, channels = embeddings.shape
        pairs = embeddings.unsqueeze(2).expand(batch, length, length, channels)
        pairs = torch.cat([pairs, pairs.permute(0, 2, 1, 3)], dim=3)
        logits = self.proj(pairs.permute(0, 3, 1, 2))
        upper = torch.triu(logits)
        lower = torch.triu(logits, diagonal=1).transpose(-1, -2)
        return (upper + lower).squeeze(1)


class SecondaryStructurePredictor(nn.Module):
    def __init__(self, extractor, hidden_size):
        super().__init__()
        self.extractor = extractor
        self.cnn = ContactHead(hidden_size)

    def forward(self, tokens, attn_mask):
        return self.cnn(self.extractor(tokens, attn_mask))
