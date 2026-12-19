"""5-fold RealMLP (pytabkit) on the GPU. Saves out-of-fold and test logits to preds/ for stack.py.

Usage: python scripts/realmlp.py <data_dir> [seed] [n_epochs] [batch_size] [max_folds]
With max_folds < 5 it only prints scores (a quick screen) and saves nothing.
Same folds as cv_v3.py. Inputs: raw columns plus the target-free features (counts, residuals).
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytabkit import RealMLP_TD_Classifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from features import load, base_features, logit  # noqa: E402

warnings.filterwarnings("ignore")
d = Path(sys.argv[1])
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
batch = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
max_folds = int(sys.argv[5]) if len(sys.argv) > 5 else 5
name = f"realmlp_s{seed}_e{epochs}_b{batch}"
device = "cuda" if torch.cuda.is_available() else "cpu"

train, test, y = load(d)
(raw, raw_t), (extra, extra_t), _, _ = base_features(train, test)
X = pd.concat([raw, extra], axis=1)
T = pd.concat([raw_t, extra_t], axis=1)
oof, pred = np.zeros(len(X)), np.zeros(len(T))

for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
    t = time.time()
    m = RealMLP_TD_Classifier(device=device, random_state=seed + fold, n_epochs=epochs, batch_size=batch,
                              val_metric_name="1-auc_ovr", verbosity=0)
    m.fit(X.iloc[tr], y[tr])  # picks the best epoch on its own inner holdout, not on this fold's rows
    oof[va] = logit(m.predict_proba(X.iloc[va])[:, 1])
    pred += logit(m.predict_proba(T)[:, 1]) / 5
    print(f"fold {fold} {name}: {roc_auc_score(y[va], oof[va]):.5f} ({time.time()-t:.0f}s)", flush=True)
    if fold == max_folds < 5:
        sys.exit(0)

np.save(d / "preds" / f"oof_{name}.npy", oof)
np.save(d / "preds" / f"test_{name}.npy", pred)
print(f"{name}: CV AUC {roc_auc_score(y, oof):.5f}", flush=True)
