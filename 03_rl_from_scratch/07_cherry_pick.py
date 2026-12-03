#!/usr/bin/env python3
"""Pick 5 of the 20 seeds after seeing the scores, and the same data "proves" opposite conclusions.

Uses the per-seed final-20 means of the red (gamma=1) and yellow (gamma=0.99) cars from
runs/01_reinforce/diagnostics.json (written by 01_diagnostics.py). Seeds are sorted by
yellow minus red; the 5 most favourable to each car are compared with a paired t-test
(same seed, both cars), next to the honest comparison over all 20 seeds.

Usage: .venv/bin/python 07_cherry_pick.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
groups = json.loads((ROOT / "runs" / "01_reinforce" / "diagnostics.json").read_text())["groups"]
red = np.array(groups["gamma1.0_no_baseline"]["final20_per_seed"])
yellow = np.array(groups["gamma0.99_no_baseline"]["final20_per_seed"])
diff = yellow - red
order = np.argsort(diff)

for label, seeds in (("best for yellow", order[-5:]), ("best for red", order[:5]), ("all 20", np.arange(len(red)))):
    seeds = np.sort(seeds)
    p = stats.ttest_rel(yellow[seeds], red[seeds]).pvalue
    print(f"{label:16s} seeds {seeds.tolist()}: yellow {yellow[seeds].mean():.1f}, red {red[seeds].mean():.1f}, "
          f"yellow - red {diff[seeds].mean():+.1f}, paired t-test p = {p:.4f}")
print(f"seeds 0-4 (fixed in advance): yellow {yellow[:5].mean():.1f}, red {red[:5].mean():.1f}")
