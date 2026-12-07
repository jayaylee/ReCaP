"""POPE F1 ('yes' = positive) on the leading yes/no word of each response.

    python scripts/score_pope.py <samples_pope.jsonl>
"""
import json
import re
import sys


def normalize(text):
    s = re.sub(r"[^a-z]", "", str(text).strip().lower())
    if s.startswith("yes"):
        return "yes"
    if s.startswith("no"):
        return "no"
    return s or "?"


def score(path):
    tp = fp = fn = tn = n = 0
    for line in open(path):
        r = json.loads(line)
        gt = str(r["target"]).strip().lower()
        pred = normalize(r["filtered_resps"][0] if r.get("filtered_resps") else "")
        n += 1
        tp += gt == "yes" and pred == "yes"
        fp += gt == "no" and pred == "yes"
        fn += gt == "yes" and pred == "no"
        tn += gt == "no" and pred == "no"
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(n=n, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                acc=(tp + tn) / n if n else 0.0, prec=prec, rec=rec,
                yes_ratio=(tp + fp) / n if n else 0.0)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        s = score(p)
        print(f"{p}\n  n={s['n']}  f1={100 * s['f1']:.2f}  acc={100 * s['acc']:.2f}  "
              f"prec={100 * s['prec']:.2f}  rec={100 * s['rec']:.2f}  yes_ratio={s['yes_ratio']:.3f}")
