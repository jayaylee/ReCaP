"""ReCaP token selection: reliability-weighted quality fusion and conditional DPP."""
import torch


def map_dpp(kernel, m):
    """Greedy MAP inference for a DPP. Adapted from CDPruner (Apache-2.0)."""
    B, N, _ = kernel.shape
    device = kernel.device
    barange = torch.arange(B, device=device)
    cis = torch.zeros((m, B, N), device=device)
    di2s = torch.diagonal(kernel, dim1=1, dim2=2).clone()
    select_idx = torch.empty((m, B), dtype=torch.long, device=device)
    for i in range(m):
        j = torch.argmax(di2s, dim=-1)
        select_idx[i] = j
        eis = (kernel[barange, j] - torch.einsum('tb,tbn->bn', cis[:i, barange, j], cis[:i])) \
            / torch.sqrt(di2s[barange, j].clamp(min=1e-10)).unsqueeze(-1)
        cis[i, :, :] = eis
        di2s -= torch.square(eis)
        di2s[barange, j] = -float('inf')
    return select_idx


def fused_quality(relevance, saliency, alpha):
    """ReCaP quality q = r^alpha * s^(1 - alpha) on min-max normalized scores."""
    a = relevance.new_tensor(float(alpha))
    rng = relevance.max() - relevance.min()
    if rng > 1e-6:
        p_r = (relevance - relevance.min() + 1e-6) / rng
    else:
        p_r = torch.full_like(relevance, 0.5)
    s_rng = (saliency.max() - saliency.min()).clamp(min=1e-12)
    p_s = (saliency - saliency.min()) / (s_rng + 1e-6) + 1e-3
    return (p_r ** a) * (p_s ** (1.0 - a))


def select_tokens(similarity, relevance, saliency, m, alpha):
    """Keep m of N tokens for one image. Returns an (N,) bool mask."""
    N = similarity.shape[0]
    q = fused_quality(relevance, saliency, alpha)
    kernel = (q.unsqueeze(1) * similarity * q.unsqueeze(0)).unsqueeze(0)
    idx = map_dpp(kernel, m)[:, 0]
    keep = torch.zeros(N, dtype=torch.bool, device=similarity.device)
    keep[idx] = True
    return keep
