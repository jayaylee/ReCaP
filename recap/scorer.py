"""ReCaP scores: query relevance r and query-agnostic saliency s from SigLIP2."""
import torch
import torch.nn.functional as F


class SiglipScorer:
    """Scores merged Qwen3-VL visual tokens with a SigLIP2 text tower and pooling head."""

    def __init__(self, checkpoint, device="cuda", dtype=torch.float32):
        from transformers import AutoModel, AutoProcessor

        self.checkpoint = checkpoint
        self.device = device
        self.dtype = dtype
        self.model = AutoModel.from_pretrained(checkpoint, dtype=dtype).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        vision = self.model.vision_model
        self.head = vision.head
        self.post_ln = vision.post_layernorm
        self.text_embeds = None

    @torch.no_grad()
    def embed_text(self, prompt):
        """Embed the query with the SigLIP2 text tower."""
        inputs = self.processor(text=[prompt], padding="max_length", truncation=True,
                                return_tensors="pt").to(self.device)
        self.text_embeds = self.model.get_text_features(**inputs).to(self.dtype)
        return self.text_embeds

    @torch.no_grad()
    def relevance(self, premerge, grid_thw, merge_size):
        """Query relevance r per merged token."""
        if self.text_embeds is None:
            raise RuntimeError("call embed_text() first")
        merged = _pool_merged(premerge, grid_thw, merge_size)
        aligned = self._map_head_tokens(merged)
        ie = F.normalize(aligned.to(self.text_embeds.dtype), dim=-1)
        te = F.normalize(self.text_embeds, dim=-1)
        return torch.matmul(ie, te.t()).mean(dim=-1)

    @torch.no_grad()
    def saliency(self, premerge, grid_thw, merge_size):
        """Query-agnostic saliency s per merged token."""
        m2 = merge_size ** 2
        out, off = [], 0
        for t, h, w in grid_thw.tolist():
            n_patch = t * h * w
            a = self._probe_attention(premerge[off:off + n_patch])
            out.append(a.reshape(-1, m2).mean(dim=1))
            off += n_patch
        return torch.cat(out)

    def _map_head_tokens(self, X):
        attn = self.head.attention
        E = attn.embed_dim
        X = self.post_ln(X.to(attn.in_proj_weight.dtype))
        v = F.linear(X, attn.in_proj_weight[2 * E:3 * E], attn.in_proj_bias[2 * E:3 * E])
        o = attn.out_proj(v)
        return o + self.head.mlp(self.head.layernorm(o))

    def _probe_attention(self, patches):
        attn = self.head.attention
        E, H = attn.embed_dim, attn.num_heads
        hd = E // H
        X = self.post_ln(patches.to(attn.in_proj_weight.dtype))
        Wq, bq = attn.in_proj_weight[0:E], attn.in_proj_bias[0:E]
        Wk, bk = attn.in_proj_weight[E:2 * E], attn.in_proj_bias[E:2 * E]
        probe = self.head.probe.reshape(1, E).to(X.dtype)
        q = (probe @ Wq.t() + bq).reshape(H, hd)
        k = (X @ Wk.t() + bk).reshape(-1, H, hd)
        logits = torch.einsum('hd,phd->hp', q, k) / (hd ** 0.5)
        return torch.softmax(logits, dim=-1).mean(0)


def _pool_merged(feats, grid_thw, merge_size):
    m2 = merge_size ** 2
    chunks, off = [], 0
    for t, h, w in grid_thw.tolist():
        n_patch = t * h * w
        chunks.append(feats[off:off + n_patch].view(n_patch // m2, m2, -1).mean(dim=1))
        off += n_patch
    return torch.cat(chunks, dim=0)
