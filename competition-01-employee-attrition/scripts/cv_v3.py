"""5-fold v3 models. Saves out-of-fold and test predictions (as logits) to preds/ for stacking.

Usage: python scripts/cv_v3.py <data_dir> [--seed N] [--gpu] <model> [<model> ...]
Models: lgb4_raw, lgb4_glm, xgb3_glm, cat4
The outer folds never change (seed 42), so every run can be stacked. --seed changes the models,
the target encoding and the GLM start; files get a _s<N> suffix when N is not 42.
--gpu runs XGBoost and CatBoost on the GPU.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from features import load, base_features, target_encode, glm_start, logit  # noqa: E402

warnings.filterwarnings("ignore")
args = sys.argv[2:]
SEED, GPU = 42, "--gpu" in args
if "--seed" in args:
    SEED = int(args[args.index("--seed") + 1])
    del args[args.index("--seed"):args.index("--seed") + 2]
models = [a for a in args if a != "--gpu"]
data_dir = Path(sys.argv[1])
suffix = "" if SEED == 42 else f"_s{SEED}"
out = data_dir / "preds"
out.mkdir(exist_ok=True)
train, test, y = load(data_dir)
(raw, raw_t), (extra, extra_t), (keys, keys_t), cols = base_features(train, test)
cats = raw.select_dtypes("category").columns.tolist()
pick = lambda df, idx: df.iloc[idx].reset_index(drop=True)

oof = {m: np.zeros(len(raw)) for m in models}
pred = {m: np.zeros(len(raw_t)) for m in models}
LGB = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=4, min_child_samples=200,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5, verbosity=-1, seed=SEED)

for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(raw, y), 1):
    t0 = time.time()
    need_te = any(m.endswith("glm") for m in models)
    if need_te:
        te_tr, (te_va, te_t) = target_encode(pick(keys, tr), y[tr], [pick(keys, va), keys_t], seed=SEED)
        enc_tr = pd.concat([te_tr, pick(extra, tr)], axis=1)
        enc_va = pd.concat([te_va, pick(extra, va)], axis=1)
        enc_t = pd.concat([te_t, extra_t], axis=1)
        g_tr, (g_va, g_t) = glm_start(enc_tr, y[tr], [enc_va, enc_t], seed=SEED)
        all_tr = pd.concat([pick(raw, tr), enc_tr], axis=1)
        all_va = pd.concat([pick(raw, va), enc_va], axis=1)
        all_t = pd.concat([raw_t, enc_t], axis=1)

    for m in models:
        t = time.time()
        if m == "lgb4_raw":
            a, b, c, ia, ib, ic = pick(raw, tr), pick(raw, va), raw_t, None, None, None
        else:
            a, b, c, ia, ib, ic = all_tr, all_va, all_t, g_tr, g_va, g_t

        if m.startswith("lgb"):
            da = lgb.Dataset(a, y[tr], init_score=ia)
            db = lgb.Dataset(b, y[va], init_score=ib, reference=da)
            bst = lgb.train(LGB, da, 20000, valid_sets=[db], callbacks=[lgb.early_stopping(200, verbose=False)])
            oof[m][va] = bst.predict(b, raw_score=True) + (0 if ib is None else ib)
            pred[m] += (bst.predict(c, raw_score=True) + (0 if ic is None else ic)) / 5
        elif m == "xgb3_glm":
            da = xgb.DMatrix(a, y[tr], base_margin=ia, enable_categorical=True)
            db = xgb.DMatrix(b, y[va], base_margin=ib, enable_categorical=True)
            dc = xgb.DMatrix(c, base_margin=ic, enable_categorical=True)
            params = dict(objective="binary:logistic", eval_metric="auc", max_depth=3, eta=0.05, subsample=0.8,
                          colsample_bytree=0.5, min_child_weight=20, reg_lambda=5, tree_method="hist", seed=SEED,
                          device="cuda" if GPU else "cpu")
            bst = xgb.train(params, da, 20000, evals=[(db, "va")], early_stopping_rounds=200, verbose_eval=False)
            r = (0, bst.best_iteration + 1)
            oof[m][va] = bst.predict(db, output_margin=True, iteration_range=r)
            pred[m] += bst.predict(dc, output_margin=True, iteration_range=r) / 5
        elif m == "cat4":
            a, b, c = pick(raw, tr), pick(raw, va), raw_t
            cb = CatBoostClassifier(iterations=8000, depth=4, learning_rate=0.08, l2_leaf_reg=5, eval_metric="AUC",
                                    cat_features=cats, od_type="Iter", od_wait=200, random_seed=SEED, verbose=False,
                                    allow_writing_files=False, task_type="GPU" if GPU else "CPU")
            cb.fit(a, y[tr], eval_set=(b, y[va]))
            oof[m][va] = logit(cb.predict_proba(b)[:, 1])
            pred[m] += logit(cb.predict_proba(c)[:, 1]) / 5
        print(f"fold {fold} {m}: {roc_auc_score(y[va], oof[m][va]):.5f} ({time.time()-t:.0f}s)", flush=True)
    print(f"fold {fold} done in {time.time()-t0:.0f}s", flush=True)

for m in models:
    np.save(out / f"oof_{m}{suffix}.npy", oof[m])
    np.save(out / f"test_{m}{suffix}.npy", pred[m])
    print(f"{m}{suffix}: CV AUC {roc_auc_score(y, oof[m]):.5f}", flush=True)
