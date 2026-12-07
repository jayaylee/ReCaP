"""ReCaP calibration target: per-token answer influence on the model's own greedy answer."""
import torch


class AnswerInfluence:
    """Answer influence u_i of each merged visual token (Qwen3-VL)."""

    def __init__(self, model, processor, ans_tokens=4):
        from qwen_vl_utils import process_vision_info

        self.model = model
        self.processor = processor
        self.ans_tokens = ans_tokens
        self._process_vision_info = process_vision_info
        self._stash = {}
        inner = model.model
        orig = inner.get_image_features

        def hooked(pixel_values, image_grid_thw):
            img, deep = orig(pixel_values, image_grid_thw)
            img = [t.requires_grad_(True) for t in img]
            deep = [t.requires_grad_(True) for t in deep]
            self._stash["img"], self._stash["deep"] = img, deep
            return img, deep

        inner.get_image_features = hooked

    def build_inputs(self, image, prompt):
        msg = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        images, videos = self._process_vision_info(msg)
        return self.processor(text=[text], images=images, videos=videos, padding=True,
                              return_tensors="pt").to(self.model.device)

    def __call__(self, inputs):
        """Return u (N,), or None if the greedy answer is empty."""
        model = self.model
        plen = inputs["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=self.ans_tokens,
                                 do_sample=False, use_cache=True)
        ans = gen[0, plen:]
        if ans.numel() == 0:
            return None

        full_ids = torch.cat([inputs["input_ids"][0], ans], dim=0).unsqueeze(0)
        with torch.enable_grad():
            out = model(input_ids=full_ids, attention_mask=torch.ones_like(full_ids),
                        pixel_values=inputs["pixel_values"],
                        image_grid_thw=inputs["image_grid_thw"], use_cache=False)
            logits = out.logits[0]
            apos = torch.arange(plen - 1, plen - 1 + ans.numel(), device=logits.device)
            logp = torch.log_softmax(logits[apos].float(), dim=-1)
            target = 0.0
            for j in range(ans.numel()):
                target = target + logp[j, int(ans[j])]
            sites = list(self._stash["img"]) + list(self._stash["deep"])
            grads = torch.autograd.grad(target, sites, retain_graph=False)

        n = self._stash["img"][0].shape[0]
        u = torch.zeros(n, device=model.device, dtype=torch.float32)
        with torch.no_grad():
            for h, g in zip(sites, grads):
                if h.shape[0] == n:
                    u += (h.float() * g.float()).sum(-1).abs()
        return u.cpu().numpy()
