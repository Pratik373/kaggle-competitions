"""Average each model's seeds (logits) into preds/<split>_<model>_avg.npy.

Usage: python scripts/average_seeds.py <data_dir> <model> [<model> ...]
Picks up <model>.npy (seed 42) and every <model>_s<N>.npy.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

d = Path(sys.argv[1])
y = (pd.read_csv(d / "train.csv", usecols=["attrition"]).attrition == "Yes").astype(int).to_numpy()
for m in sys.argv[2:]:
    for split in ["oof", "test"]:
        files = [d / "preds" / f"{split}_{m}.npy"] + sorted((d / "preds").glob(f"{split}_{m}_s*.npy"))
        avg = np.mean([np.load(f) for f in files], axis=0)
        np.save(d / "preds" / f"{split}_{m}_avg.npy", avg)
        if split == "oof":
            print(f"{m}: {len(files)} seeds, averaged CV AUC {roc_auc_score(y, avg):.5f}")
