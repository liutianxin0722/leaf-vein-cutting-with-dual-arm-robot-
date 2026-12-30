"""
Various positional encodings for the transformer.

This file mirrors the ACT/DETR positional-encoding style, with one addition:
`PositionEmbeddingSine1D` for the no-image tobacco policy's token sequences.
"""

import math

import torch
from torch import nn


class PositionEmbeddingSine(nn.Module):
    """
    Standard sine/cosine position embedding, very similar to the one used by
    Attention Is All You Need, generalized to work on image-like feature maps.

    This is adapted from ACT/DETR's image positional encoding. It accepts a
    tensor shaped [B, C, H, W] and returns [B, 2*num_pos_feats, H, W].
    """

    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, tensor):
        x = tensor
        not_mask = torch.ones_like(x[:, 0])
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class PositionEmbeddingSine1D(nn.Module):
    """
    ACT/DETR-style fixed sine/cosine position embedding for token sequences.

    It accepts either an integer sequence length or a tensor shaped [B, T, C],
    and returns a table shaped [1, T, num_pos_feats].
    """

    def __init__(self, num_pos_feats=256, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, tensor_or_length, device=None):
        if isinstance(tensor_or_length, int):
            length = tensor_or_length
            if device is None:
                device = torch.device("cpu")
        else:
            length = tensor_or_length.shape[1]
            device = tensor_or_length.device

        pos_embed = torch.arange(1, length + 1, dtype=torch.float32, device=device).unsqueeze(1)
        if self.normalize:
            eps = 1e-6
            pos_embed = pos_embed / (pos_embed[-1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos = pos_embed / dim_t
        pos = torch.stack((pos[:, 0::2].sin(), pos[:, 1::2].cos()), dim=2).flatten(1)
        return pos.unsqueeze(0)


class PositionEmbeddingLearned(nn.Module):
    """
    Absolute learned position embedding, adapted from ACT/DETR.
    """

    def __init__(self, num_pos_feats=256):
        super().__init__()
        self.row_embed = nn.Embedding(50, num_pos_feats)
        self.col_embed = nn.Embedding(50, num_pos_feats)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.row_embed.weight)
        nn.init.uniform_(self.col_embed.weight)

    def forward(self, tensor_list):
        x = tensor_list.tensors if hasattr(tensor_list, "tensors") else tensor_list
        h, w = x.shape[-2:]
        i = torch.arange(w, device=x.device)
        j = torch.arange(h, device=x.device)
        x_emb = self.col_embed(i)
        y_emb = self.row_embed(j)
        pos = torch.cat(
            [
                x_emb.unsqueeze(0).repeat(h, 1, 1),
                y_emb.unsqueeze(1).repeat(1, w, 1),
            ],
            dim=-1,
        ).permute(2, 0, 1).unsqueeze(0).repeat(x.shape[0], 1, 1, 1)
        return pos


def get_sinusoid_encoding_table(length, hidden_dim, normalize=True):
    """Return [1, length, hidden_dim] fixed sine/cosine sequence encoding."""
    return PositionEmbeddingSine1D(hidden_dim, normalize=normalize)(length)


def build_position_encoding(args):
    n_steps = args.hidden_dim // 2
    if args.position_embedding in ("v2", "sine"):
        position_embedding = PositionEmbeddingSine(n_steps, normalize=True)
    elif args.position_embedding in ("v3", "learned"):
        position_embedding = PositionEmbeddingLearned(n_steps)
    else:
        raise ValueError("not supported {}".format(args.position_embedding))

    return position_embedding
