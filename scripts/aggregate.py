"""Per-benchmark scores and Rel. (%) against the full-token baseline.

    python scripts/aggregate.py results/qwen3vl-8b
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_pope import score as pope_score  # noqa: E402

TASKS = {
    "mme": ("MME", "mme_perception_score,none", 1),
    "pope": ("POPE", None, 100),
    "scienceqa_img": ("SQA", "exact_match,none", 100),
    "mmbench_en_dev": ("MMB", "gpt_eval_score,none", 1),
    "mmmu_val": ("MMMU", "mmmu_acc,none", 100),
    "gqa": ("GQA", "exact_match,none", 100),
    "ai2d": ("AI2D", "exact_match,flexible-extract", 100),
    "textvqa_val_ocr": ("VQA-T", "exact_match,none", 100),
    "ocrbench": ("OCRB", "ocrbench_accuracy,none", 100),
    "docvqa_val": ("DocVQA", "anls,none", 100),
}


def headline(task, cell):
    if task == "pope":
        samples = sorted(glob.glob(f"{cell}/*/*samples_pope*.jsonl"))
        return 100 * pope_score(samples[-1])["f1"] if samples else None
    results = sorted(r for r in glob.glob(f"{cell}/*/*_results.json") if "/submissions/" not in r)
    if not results:
        return None
    metrics = json.load(open(results[-1]))["results"].get(task, {})
    key, scale = TASKS[task][1], TASKS[task][2]
    if key not in metrics:
        key = next((k for k in metrics if k.split(",")[0] == key.split(",")[0]), None)
    return scale * metrics[key] if key else None


def main(root):
    table = {}
    for cell in glob.glob(f"{root}/*__*"):
        task, tag = os.path.basename(cell).split("__", 1)
        if task in TASKS:
            table.setdefault(tag, {})[task] = headline(task, cell)
    base = table.get("baseline", {})
    tags = ["baseline"] + sorted((t for t in table if t != "baseline"),
                                 key=lambda t: (-int(t.split("_t")[1].split("_")[0]) if "_t" in t else 0, t))
    print(f"{'method':22s}" + "".join(f"{TASKS[t][0]:>8s}" for t in TASKS) + f"{'Rel.':>8s}")
    for tag in tags:
        if tag not in table:
            continue
        row = table[tag]
        rel = [100 * row[t] / base[t] for t in TASKS if row.get(t) is not None and base.get(t)]
        cells = "".join(f"{row[t]:8.1f}" if row.get(t) is not None else f"{'--':>8s}" for t in TASKS)
        rel_s = f"{sum(rel) / len(rel):7.1f}%" if rel else f"{'--':>8s}"
        print(f"{tag:22s}{cells}{rel_s}  ({len(rel)}/{len(TASKS)} benchmarks)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/qwen3vl-8b")
