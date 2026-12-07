"""lmms-eval model `qwen3_vl_recap`: Qwen3-VL with ReCaP.

Adapted from lmms-eval's Qwen3-VL wrapper (MIT). model_args: budget, alpha, siglip.
"""
import time
from typing import List, Optional

import numpy as np
from loguru import logger as eval_logger
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.models.chat.qwen3_vl import Qwen3_VL as Qwen3VLChat
from lmms_eval.models.chat.qwen3_vl import process_vision_info
from lmms_eval.models.model_utils.gen_metrics import log_metrics
from lmms_eval.models.model_utils.reasoning_model_utils import parse_reasoning_model_answer
from lmms_eval.protocol import ChatMessages


class Qwen3VLReCaP(Qwen3VLChat):
    is_simple = False

    def __init__(self, pretrained: str = "Qwen/Qwen3-VL-8B-Instruct",
                 budget: Optional[int] = None, alpha: Optional[float] = None,
                 siglip: Optional[str] = None, **kwargs) -> None:
        super().__init__(pretrained=pretrained, **kwargs)
        self.recap = budget is not None
        self._scorer = None
        if not self.recap:
            eval_logger.info("[ReCaP] off (full-token baseline)")
            return

        from recap.qwen3vl import enable_recap
        from recap.registry import MODELS
        from recap.scorer import SiglipScorer

        cfg = MODELS.get(pretrained, {})
        alpha = cfg.get("alpha") if alpha is None else float(alpha)
        siglip = siglip or cfg.get("siglip")
        if alpha is None or siglip is None:
            raise ValueError(f"{pretrained} is not in recap/registry.py: pass alpha= and siglip=")
        self._scorer = SiglipScorer(siglip, device=self._device)
        enable_recap(self.model, self._scorer, budget=int(budget), alpha=alpha)
        eval_logger.info(f"[ReCaP] on: budget={budget} alpha={alpha} siglip={siglip}")

    def generate_until(self, requests: List[Instance]) -> List[str]:
        from recap.qwen3vl import prepare_pruned_generate

        res = []

        def _collate(x):
            return x[0], x[0]

        re_ords = utils.Collator([reg.args for reg in requests], _collate, group_fn=lambda x: x[2], grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        num_iters = len(requests) // self.batch_size if len(requests) % self.batch_size == 0 else len(requests) // self.batch_size + 1
        pbar = tqdm(total=num_iters, disable=(self.rank != 0), desc="Model Responding")
        e2e_latency = 0
        total_tokens = 0
        for chunk in chunks:
            ctx, doc_to_messages, all_gen_kwargs, doc_id, task, split = zip(*chunk)
            chat_messages = [doc_to_messages[idx](self.task_dict[task][split][ids]) for idx, (ids, task, split) in enumerate(zip(doc_id, task, split))]
            chat_messages: List[ChatMessages] = [ChatMessages(**{"messages": message}) for message in chat_messages]
            visuals = []
            videos = []
            for messages in chat_messages:
                visual, video, _ = messages.extract_media()
                visuals.append(visual)
                videos.append(video)
            visuals = self.flatten(visuals)
            videos = self.flatten(videos)
            gen_kwargs = all_gen_kwargs[0]

            video_kwargs = {
                "max_pixels": self.max_pixels,
                "min_pixels": self.min_pixels,
            }
            if self.fps is not None:
                video_kwargs["fps"] = self.fps
            else:
                video_kwargs["nframes"] = self.max_num_frames
            batched_messages = [chat_message.to_hf_messages(video_kwargs=video_kwargs) for chat_message in chat_messages]
            texts = self.processor.apply_chat_template(batched_messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(batched_messages)
            if video_inputs is not None:
                total_frames = video_inputs[0].shape[0]
                indices = np.linspace(0, total_frames - 1, self.max_num_frames, dtype=int)
                if total_frames - 1 not in indices:
                    indices = np.append(indices, total_frames - 1)
                video_inputs[0] = video_inputs[0][indices]
            padding_side = "left" if self.batch_size > 1 else "right"
            inputs = self.processor(text=texts, images=image_inputs, videos=video_inputs, padding=True, padding_side=padding_side, return_tensors="pt")

            if self.device_map == "auto":
                inputs = inputs.to("cuda")
            else:
                inputs = inputs.to(self.device)

            default_gen_kwargs = {
                "max_new_tokens": 128,
                "temperature": 0.0,
                "top_p": None,
                "num_beams": 1,
            }
            current_gen_kwargs = {**default_gen_kwargs, **gen_kwargs}
            pad_token_id = self.tokenizer.pad_token_id

            if current_gen_kwargs["temperature"] > 0:
                current_gen_kwargs["do_sample"] = True
            else:
                current_gen_kwargs["do_sample"] = False
                current_gen_kwargs["temperature"] = None
                current_gen_kwargs["top_p"] = None
                current_gen_kwargs["top_k"] = None

            # ReCaP
            gen_inputs, pruned = inputs, False
            if self.recap and inputs.get("pixel_values", None) is not None and inputs.get("pixel_values_videos", None) is None:
                self._scorer.embed_text(ctx[0] if len(ctx) else "")
                gen_inputs = prepare_pruned_generate(self.model, inputs)
                pruned = "inputs_embeds" in gen_inputs

            start_time = time.time()
            cont = self.model.generate(
                **gen_inputs,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=pad_token_id,
                do_sample=current_gen_kwargs["do_sample"],
                temperature=current_gen_kwargs["temperature"],
                top_p=current_gen_kwargs["top_p"],
                num_beams=current_gen_kwargs["num_beams"],
                max_new_tokens=current_gen_kwargs["max_new_tokens"],
                top_k=current_gen_kwargs.get("top_k", None),
                use_cache=self.use_cache,
            )
            end_time = time.time()

            if pruned:
                generated_ids_trimmed = [row for row in cont]
            else:
                generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)]
            answers = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

            e2e_latency += end_time - start_time
            total_tokens += sum(len(ids) for ids in generated_ids_trimmed)

            for ans, context in zip(answers, texts):
                clean_ans = parse_reasoning_model_answer(ans)
                res.append(clean_ans)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), clean_ans)
                pbar.update(1)
        res = re_ords.get_original(res)

        avg_speed = total_tokens / e2e_latency if e2e_latency > 0 else 0
        log_metrics(total_tokens=total_tokens, e2e_latency=e2e_latency, avg_speed=avg_speed,
                    additional_metrics={"rank": self.rank})

        pbar.close()
        return res
