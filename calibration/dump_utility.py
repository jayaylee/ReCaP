"""ReCaP calibration: per-pair AUC of query relevance against answer influence.

    python calibration/dump_utility.py --model qwen3vl-8b --out calib_8b.json
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recap.registry import model_config  # noqa: E402

TASKS = ["textvqa", "scienceqa", "gqa", "pope", "mme", "mmbench"]
SHORT = "\nAnswer the question using a single word or phrase."
LETTER = "Answer with the option's letter from the given choices directly."


def auc(score, labels):
    """Mann-Whitney AUC with average ranks for ties."""
    n_pos = int(labels.sum())
    n_neg = len(score) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    ranks = ((csum - cnt + csum - 1) / 2.0)[inv]
    return float((ranks[labels].sum() - n_pos * (n_pos - 1) / 2.0) / (n_pos * n_neg))


def calibration_inputs(task, seed):
    """Yield (image, prompt) for one benchmark in a seeded random order."""
    from datasets import load_dataset

    def order(n):
        idx = list(range(n))
        random.Random(seed).shuffle(idx)
        return idx

    if task == "textvqa":
        ds = load_dataset("lmms-lab/textvqa", split="validation")
        for i in order(len(ds)):
            ex = ds[i]
            ocr = ", ".join(ex["ocr_tokens"]) if ex["ocr_tokens"] else ""
            yield ex["image"], f"{ex['question']}\nReference OCR token: {ocr}{SHORT}"
    elif task == "scienceqa":
        ds = load_dataset("lmms-lab/ScienceQA", "ScienceQA-IMG", split="test")
        for i in order(len(ds)):
            ex = ds[i]
            opts = " ".join(f"{chr(65 + k)}. {c}" for k, c in enumerate(ex["choices"]))
            yield ex["image"], f"Question: {ex['question']}\nOptions: {opts}\n{LETTER}"
    elif task == "gqa":
        imgs = load_dataset("lmms-lab/GQA", "testdev_balanced_images", split="testdev")
        id2img = {r["id"]: r["image"] for r in imgs}
        qs = load_dataset("lmms-lab/GQA", "testdev_balanced_instructions", split="testdev")
        for i in order(len(qs)):
            ex = qs[i]
            yield id2img[ex["imageId"]], ex["question"] + SHORT
    elif task == "pope":
        ds = load_dataset("lmms-lab/POPE", split="test")
        for i in order(len(ds)):
            yield ds[i]["image"], ds[i]["question"] + SHORT
    elif task == "mme":
        ds = load_dataset("lmms-lab/MME", split="test")
        for i in order(len(ds)):
            yield ds[i]["image"], ds[i]["question"]
    elif task == "mmbench":
        ds = load_dataset("lmms-lab/MMBench_EN", "default", split="dev")
        for i in order(len(ds)):
            ex = ds[i]
            opts = " ".join(f"{o}. {ex[o]}" for o in "ABCD" if ex[o] and str(ex[o]) != "nan")
            yield ex["image"], f"{ex.get('hint') or ''}\n{ex['question']}\n{opts}\n{LETTER}"
    else:
        raise ValueError(task)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="qwen3vl-8b", help="qwen3vl-8b | qwen3vl-4b | HF id")
    ap.add_argument("--siglip", default=None, help="override the SigLIP2 checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--n-per-task", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ans-tokens", type=int, default=4, help="greedy answer length used as target")
    args = ap.parse_args()

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from recap.qwen3vl import patch_vision_tap
    from recap.scorer import SiglipScorer
    from recap.utility import AnswerInfluence

    try:
        cfg = model_config(args.model)
        hf_id, siglip = cfg["hf_id"], args.siglip or cfg["siglip"]
    except KeyError:
        hf_id, siglip = args.model, args.siglip
        if siglip is None:
            ap.error("--siglip is required for a model that is not in recap/registry.py")

    print(f"[load] {hf_id} + {siglip}", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        hf_id, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0").eval()
    processor = AutoProcessor.from_pretrained(hf_id)
    scorer = SiglipScorer(siglip, device=model.device)
    patch_vision_tap(model)
    influence = AnswerInfluence(model, processor, ans_tokens=args.ans_tokens)
    sms = model.config.vision_config.spatial_merge_size

    rows, t0 = [], time.time()
    for task in args.tasks.split(","):
        for n, (image, prompt) in enumerate(calibration_inputs(task, args.seed)):
            if n >= args.n_per_task:
                break
            try:
                inputs = influence.build_inputs(image, prompt)
                u = influence(inputs)
                if u is None:
                    continue
                scorer.embed_text(prompt)
                r = scorer.relevance(model.model.visual._premerge_hidden,
                                     inputs["image_grid_thw"], sms).float().cpu().numpy()
                if len(r) != len(u):
                    continue
                labels = np.zeros(len(u), bool)
                labels[np.argsort(-u)[:max(1, len(u) // 10)]] = True
                rows.append(dict(task=task, N=len(u), auc_r=auc(r, labels)))
            except Exception as e:
                print(f"  [skip {task} {n}] {type(e).__name__}: {e}", flush=True)
            if (n + 1) % 40 == 0:
                print(f"[{task} {n + 1}] rows={len(rows)} {time.time() - t0:.0f}s", flush=True)

    meta = dict(model=hf_id, siglip=siglip, tasks=args.tasks, n_per_task=args.n_per_task,
                seed=args.seed, ans_tokens=args.ans_tokens)
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "rows": rows}, f)
    alpha = float(np.nanmean([r["auc_r"] for r in rows])) if rows else float("nan")
    print(f"[saved] {args.out}: {len(rows)} pairs, AUC_r = {alpha:.4f}", flush=True)


if __name__ == "__main__":
    main()
