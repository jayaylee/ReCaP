"""ReCaP for Qwen3-VL: prunes merged visual tokens before generation."""
import torch
import torch.nn.functional as F
from transformers.models.qwen3_vl import modeling_qwen3_vl as M

from .selection import select_tokens


def patch_vision_tap(model):
    """Keep the per-patch vision features used for scoring."""
    visual = model.model.visual
    merger = visual.merger
    if getattr(merger, "_recap_wrapped", False):
        return
    orig_forward = merger.forward

    def wrapped(x):
        visual._premerge_hidden = x.detach()
        return orig_forward(x)

    merger.forward = wrapped
    merger._recap_wrapped = True


def _select_keep(premerge, image_grid_thw, merged_img_embeds, cfg):
    """Keep mask over the merged visual tokens of all images."""
    sms = cfg["merge_size"]
    splits = [(t * h * w) // (sms ** 2) for t, h, w in image_grid_thw.tolist()]
    n_total = merged_img_embeds.shape[0]
    assert sum(splits) == n_total, f"splits {sum(splits)} != merged {n_total}"

    tok = F.normalize(merged_img_embeds.float(), dim=-1)
    sim = tok @ tok.t()

    scorer = cfg["scorer"]
    rel = scorer.relevance(premerge, image_grid_thw, sms)
    sal = scorer.saliency(premerge, image_grid_thw, sms).to(merged_img_embeds.device)

    keep = torch.zeros(n_total, dtype=torch.bool, device=merged_img_embeds.device)
    off = 0
    for n_i in splits:
        sl = slice(off, off + n_i)
        m_i = min(max(1, cfg["budget"]), n_i)
        keep[sl] = select_tokens(sim[sl, sl], rel[sl], sal[sl], m_i, cfg["alpha"])
        off += n_i
    return keep


@torch.no_grad()
def prepare_pruned_generate(model, inputs):
    """Return pruned generate() inputs (batch size 1, images only)."""
    mm = model.model
    cfg = getattr(mm, "_recap_cfg", None)
    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask", None)
    pixel_values = inputs.get("pixel_values", None)
    image_grid_thw = inputs.get("image_grid_thw", None)
    if cfg is None or pixel_values is None:
        return dict(inputs)
    assert input_ids.shape[0] == 1, "ReCaP pruning assumes batch size 1."
    device = input_ids.device

    inputs_embeds = mm.get_input_embeddings()(input_ids)
    image_embeds, deepstack = mm.get_image_features(pixel_values, image_grid_thw)
    image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
    image_mask, _ = mm.get_placeholder_mask(
        input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
    image_mask = image_mask[..., 0]

    am_2d = attention_mask if (torch.is_tensor(attention_mask) and attention_mask.dim() == 2) else None
    position_ids, _ = mm.get_rope_index(input_ids, image_grid_thw, None, attention_mask=am_2d)

    img_pos = image_mask[0]
    keep = _select_keep(mm.visual._premerge_hidden, image_grid_thw, inputs_embeds[0][img_pos], cfg)

    S = input_ids.shape[1]
    global_mask = torch.ones(S, dtype=torch.bool, device=device)
    global_mask[img_pos] = keep
    K = int(global_mask.sum())

    inputs_embeds = inputs_embeds[:, global_mask, :]
    position_ids = position_ids[:, :, global_mask]
    visual_pos_masks = image_mask[:, global_mask]
    deepstack = [d[keep] for d in deepstack]

    max_pos = int(position_ids.max())
    mm.rope_deltas = torch.tensor([[max_pos + 1 - K]], device=device)
    mm._recap_prefill_state = dict(
        position_ids=position_ids, visual_pos_masks=visual_pos_masks, deepstack=deepstack)
    return dict(inputs_embeds=inputs_embeds,
                attention_mask=torch.ones((1, K), dtype=torch.long, device=device))


def patch_model_forward():
    """Qwen3VLModel.forward (transformers 4.57.6) with a pruned-prefill branch."""
    cls = M.Qwen3VLModel
    if getattr(cls, "_recap_patched", False):
        return

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, pixel_values=None,
                pixel_values_videos=None, image_grid_thw=None, video_grid_thw=None,
                cache_position=None, **kwargs):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        state = getattr(self, "_recap_prefill_state", None)
        if state is not None and inputs_embeds.shape[1] > 1:
            self._recap_prefill_state = None
            outputs = self.language_model(
                input_ids=None, position_ids=state["position_ids"],
                attention_mask=attention_mask, past_key_values=past_key_values,
                inputs_embeds=inputs_embeds, cache_position=cache_position,
                visual_pos_masks=state["visual_pos_masks"],
                deepstack_visual_embeds=state["deepstack"], **kwargs,
            )
            return M.Qwen3VLModelOutputWithPast(
                last_hidden_state=outputs.last_hidden_state,
                past_key_values=outputs.past_key_values, rope_deltas=self.rope_deltas)

        image_mask = None
        video_mask = None

        if pixel_values is not None:
            image_embeds, deepstack_image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds, deepstack_video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None and video_mask is not None:
            image_mask = image_mask[..., 0]
            video_mask = video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            image_mask = image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask = video_mask[..., 0]
            visual_pos_masks = video_mask
            deepstack_visual_embeds = deepstack_video_embeds

        if position_ids is None:
            attention_mask_tensor = (
                attention_mask if not isinstance(attention_mask, dict) else attention_mask["full_attention"]
            )
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = torch.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
                    attention_mask_tensor = (1.0 - attention_mask_tensor).int()

            prefill_compiled_stage = M.is_torchdynamo_compiling() and (
                (input_ids is not None and input_ids.shape[1] != 1)
                or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
            )
            prefill_noncompiled_stage = not M.is_torchdynamo_compiling() and (
                (cache_position is not None and cache_position[0] == 0)
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            )
            if (prefill_compiled_stage or prefill_noncompiled_stage) or self.rope_deltas is None:
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids, image_grid_thw, video_grid_thw, attention_mask=attention_mask_tensor)
                self.rope_deltas = rope_deltas
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                    if cache_position is not None else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            **kwargs,
        )
        return M.Qwen3VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            rope_deltas=self.rope_deltas,
        )

    cls.forward = forward
    cls._recap_patched = True


def enable_recap(model, scorer, budget, alpha):
    """Enable ReCaP with a per-image token budget and fusion weight alpha."""
    patch_vision_tap(model)
    patch_model_forward()
    model.model._recap_cfg = dict(
        scorer=scorer, budget=int(budget), alpha=float(alpha),
        merge_size=model.config.vision_config.spatial_merge_size)


def disable_recap(model):
    model.model.__dict__.pop("_recap_cfg", None)
