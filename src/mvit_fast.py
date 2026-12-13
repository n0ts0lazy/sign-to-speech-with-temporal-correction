"""Optional layout and indexing optimizations for torchvision MViT-v2-S."""
from functools import lru_cache
from types import MethodType

import torch
from torch.nn import functional as F
from torchvision.models.video.mvit import Pool, _interpolate


@lru_cache(maxsize=32)
def offsets(q, k, device):
    # Compute the same relative indices once per geometry, keeping them on GPU.
    i = torch.arange(q)[:, None] * max(k / q, 1.)
    j = (torch.arange(k)[None, :] + (1. - k)) * max(q / k, 1.)
    return (i - j).long().to(device)


def position(query, qsize, ksize, layer):
    b, heads, _, d = query.shape
    t, h, w = qsize
    tables = (layer.rel_pos_t, layer.rel_pos_h, layer.rel_pos_w)
    rt, rh, rw = [_interpolate(p, 2 * max(u, v) - 1)[offsets(u, v, query.device)]
                  for u, v, p in zip(qsize, ksize, tables)]
    q = query[:, :, 1:].reshape(b, heads, t, h, w, d)
    row = torch.einsum("bnthwd,hkd->bnthwk", q, rh)
    col = torch.einsum("bnthwd,wkd->bnthwk", q, rw)
    temp = q.movedim(2, 0).reshape(t, -1, d) @ rt.transpose(1, 2)
    temp = temp.reshape(t, b, heads, h, w, ksize[0]).movedim(0, 2)
    bias = (row[..., None, :, None] + col[..., None, None, :] + temp[..., :, None, None])
    return bias.reshape(b, heads, t*h*w, -1)


def attention(self, x, thw):
    b, length, _ = x.shape
    q, k, v = self.qkv(x).reshape(b, length, 3, self.num_heads, self.head_dim).transpose(1, 3).unbind(2)
    k, grid = self.pool_k(k, thw)
    v = self.pool_v(v, thw)[0]
    q, shape = self.pool_q(q, thw)
    bias = position(q, shape, grid, self)
    if self.use_sdpa:
        mask = F.pad(bias, (1, 0, 1, 0))
        # Align the row stride for efficient attention kernels.
        extra = (-mask.size(-1)) % 8
        if extra:
            mask = F.pad(mask, (0, extra))[..., :-extra]
        dtype = bias.dtype
        out = F.scaled_dot_product_attention(q.to(dtype), k.to(dtype), v.to(dtype),
                                             attn_mask=mask, scale=self.scaler)
        out = out.clone()
    else:
        scores = (self.scaler * q) @ k.transpose(-1, -2)
        scores[:, :, 1:, 1:] += bias
        dtype = scores.dtype if self.compact else None
        out = scores.softmax(dim=-1, dtype=dtype) @ v
    if self.residual_pool:
        first = 0 if self.residual_with_cls_embed else 1
        out[:, :, first:] += q[:, :, first:]
    return self.project(out.transpose(1, 2).reshape(b, -1, self.output_dim)), shape


def pool_last(self, x, thw):
    b, heads, _, channels = x.shape
    features = x[:, :, 1:].reshape(b*heads, *thw, channels).contiguous().movedim(-1, 1)
    pooled = self.pool(features)
    result = pooled.flatten(2).transpose(1, 2).reshape(b, heads, -1, channels)
    result = torch.cat((x[:, :, :1], result), dim=2)
    return self.norm_act(result), tuple(pooled.shape[2:])


def configure(model, mode):
    if mode not in {"stock", "indices", "layout", "sdpa", "fused", "compact"}:
        raise ValueError(mode)
    for block in model.blocks:
        layer = block.attn
        if mode == "stock":
            continue
        layer.use_sdpa = mode in {"sdpa", "fused"}
        layer.compact = mode == "compact"
        layer.forward = MethodType(attention, layer)
        if mode in {"layout", "sdpa"}:
            for pool in (layer.pool_q, layer.pool_k, layer.pool_v):
                if not isinstance(pool, Pool) or pool.norm_before_pool:
                    raise ValueError("Unexpected MViT pooling configuration")
                pool.pool.to(memory_format=torch.channels_last_3d)
                pool.forward = MethodType(pool_last, pool)
    return model
