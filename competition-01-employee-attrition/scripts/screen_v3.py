"""One-fold check of the v3 ideas against the depth-3 LightGBM (fold 1: 0.83610)."""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from features import load, base_features, target_encode, glm_start  # noqa: E402

warnings.filterwarnings("ignore")
train, test, y = load(Path(sys.argv[1]))
(raw, _), (extra, _), (keys, _), cols = base_features(train, test)
tr, va = next(StratifiedKFold(5, shuffle=True, random_state=42).split(raw, y))
t = time.time()
te_tr, (te_va,) = target_encode(keys.iloc[tr], y[tr], [keys.iloc[va]])
print(f"target encoding {time.time()-t:.0f}s", flush=True)

pick = lambda df, idx: df.iloc[idx].reset_index(drop=True)
sets = {
    "raw": (pick(raw, tr), pick(raw, va)),
    "raw+resid": (pd.concat([pick(raw, tr), pick(extra, tr)[["burnout_resid", "wlb_resid"]]], axis=1),
                  pd.concat([pick(raw, va), pick(extra, va)[["burnout_resid", "wlb_resid"]]], axis=1)),
    "te+cnt+resid": (pd.concat([te_tr, pick(extra, tr)], axis=1), pd.concat([te_va, pick(extra, va)], axis=1)),
}
sets["all"] = (pd.concat([sets["raw"][0], sets["te+cnt+resid"][0]], axis=1),
               pd.concat([sets["raw"][1], sets["te+cnt+resid"][1]], axis=1))


def run(name, a, b, leaves, init=None, lr=0.05):
    t = time.time()
    params = dict(objective="binary", metric="auc", learning_rate=lr, num_leaves=leaves, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5, verbosity=-1, seed=42)
    i_a, i_b = (None, None) if init is None else init
    da = lgb.Dataset(a, y[tr], init_score=i_a)
    db = lgb.Dataset(b, y[va], init_score=i_b, reference=da)
    m = lgb.train(params, da, 20000, valid_sets=[db], callbacks=[lgb.early_stopping(200, verbose=False)])
    p = m.predict(b, raw_score=True) + (0 if i_b is None else i_b)
    print(f"{name}: {roc_auc_score(y[va], p):.5f} trees={m.best_iteration} {time.time()-t:.0f}s", flush=True)
    return p


run("raw 4 leaves", *sets["raw"], 4)
run("raw+resid 4 leaves", *sets["raw+resid"], 4)
run("te+cnt+resid 4 leaves", *sets["te+cnt+resid"], 4)
run("all 4 leaves", *sets["all"], 4)
g_a, (g_b,) = glm_start(sets["te+cnt+resid"][0], y[tr], [sets["te+cnt+resid"][1]])
print(f"GLM alone: {roc_auc_score(y[va], g_b):.5f}", flush=True)
run("te+cnt+resid 4 leaves + GLM start", *sets["te+cnt+resid"], 4, init=(g_a, g_b))
run("all 4 leaves + GLM start", *sets["all"], 4, init=(g_a, g_b))
