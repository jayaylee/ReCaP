"""ReCaP per-model settings: SigLIP2 checkpoint and calibrated alpha."""
MODELS = {
    "Qwen/Qwen3-VL-8B-Instruct": dict(
        key="qwen3vl-8b", siglip="google/siglip2-so400m-patch16-naflex", alpha=0.5633),
    "Qwen/Qwen3-VL-4B-Instruct": dict(
        key="qwen3vl-4b", siglip="google/siglip2-large-patch16-256", alpha=0.6394),
}


def model_config(name):
    """Look up a model by HF id or short key (qwen3vl-8b / qwen3vl-4b)."""
    for hf_id, cfg in MODELS.items():
        if name in (hf_id, cfg["key"]):
            return dict(cfg, hf_id=hf_id)
    raise KeyError(f"unknown model {name!r}; known: {[c['key'] for c in MODELS.values()]}")
