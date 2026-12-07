"""ReCaP calibration: alpha = mean AUC_r over the calibration pairs.

    python calibration/compute_alpha.py calib_8b.json
"""
import json
import sys
from collections import defaultdict

import numpy as np


def main(paths):
    for path in paths:
        d = json.load(open(path))
        rows = d["rows"]
        by_task = defaultdict(list)
        for r in rows:
            by_task[r["task"]].append(r)
        print(f"{path}  ({d.get('meta', {}).get('model', '?')})")
        print(f"  {'task':10s} {'pairs':>5s} {'AUC_r':>6s}")
        for task, rs in by_task.items():
            print(f"  {task:10s} {len(rs):5d} {np.nanmean([r['auc_r'] for r in rs]):6.4f}")
        alpha = float(np.nanmean([r["auc_r"] for r in rows]))
        print(f"  alpha = AUC_r = {alpha:.4f}  ({len(rows)} pairs)\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
