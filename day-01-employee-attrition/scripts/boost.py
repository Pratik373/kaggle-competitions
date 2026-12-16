import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

warnings.filterwarnings("ignore")
d, out = Path(sys.argv[1]), Path(sys.argv[2])
train, test = pd.read_csv(d / "train.csv"), pd.read_csv(d / "test.csv")
y = (train.attrition == "Yes").astype(int).to_numpy()
X = train.drop(columns=["id", "attrition"])
T = test.drop(columns=["id"])
cats = X.select_dtypes("object").columns.tolist()
for c in cats:
    dt = pd.CategoricalDtype(sorted(set(X[c]) | set(T[c])))
    X[c], T[c] = X[c].astype(dt), T[c].astype(dt)

names = ["lgb_depth3", "lgb_te", "xgboost", "catboost"]
oof = {n: np.zeros(len(X)) for n in names}
pred = {n: np.zeros(len(T)) for n in names}


def keep(name, model, b, c, va):
    oof[name][va] = model.predict_proba(b)[:, 1]
    pred[name] += model.predict_proba(c)[:, 1] / 5


def fit_lgb(name, a, ya, b, yb, c, va, **kw):
    m = lgb.LGBMClassifier(n_estimators=10000, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
                           random_state=42, verbosity=-1, **kw)
    m.fit(a, ya, eval_set=[(b, yb)], eval_metric="auc", callbacks=[lgb.early_stopping(150, verbose=False)])
    keep(name, m, b, c, va)


for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
    t = time.time()
    a, b = X.iloc[tr], X.iloc[va]
    fit_lgb("lgb_depth3", a, y[tr], b, y[va], T, va, max_depth=3, num_leaves=8, learning_rate=0.05)

    te = TargetEncoder(random_state=42)
    ea = te.fit_transform(a.astype(str), y[tr])
    add = [c + "_te" for c in X.columns]
    with_te = lambda x, e: pd.concat([x.reset_index(drop=True), pd.DataFrame(e, columns=add)], axis=1)
    fit_lgb("lgb_te", with_te(a, ea), y[tr], with_te(b, te.transform(b.astype(str))), y[va],
            with_te(T, te.transform(T.astype(str))), va, num_leaves=15, min_child_samples=200, learning_rate=0.03)

    m = xgb.XGBClassifier(n_estimators=10000, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6,
                          min_child_weight=5, tree_method="hist", enable_categorical=True, eval_metric="auc",
                          early_stopping_rounds=150, random_state=42)
    m.fit(a, y[tr], eval_set=[(b, y[va])], verbose=False)
    keep("xgboost", m, b, T, va)

    m = CatBoostClassifier(iterations=5000, depth=4, learning_rate=0.08, l2_leaf_reg=5, eval_metric="AUC",
                           cat_features=cats, od_type="Iter", od_wait=100, random_seed=42, verbose=False,
                           allow_writing_files=False)
    m.fit(a, y[tr], eval_set=(b, y[va]))
    keep("catboost", m, b, T, va)

    print(f"fold {fold}: " + " ".join(f"{n}={roc_auc_score(y[va], oof[n][va]):.5f}" for n in names)
          + f" ({time.time()-t:.0f}s)", flush=True)

for n in names:
    print(f"{n}: {roc_auc_score(y, oof[n]):.5f}")


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


Z = np.column_stack([logit(oof[n]) for n in names])
ZT = np.column_stack([logit(pred[n]) for n in names])
print(f"equal blend: {roc_auc_score(y, Z.mean(axis=1)):.5f}")
stack = LogisticRegression().fit(Z, y)
print(f"stacked blend: {roc_auc_score(y, stack.decision_function(Z)):.5f} weights={stack.coef_.round(3).tolist()}")
pd.DataFrame({"id": test.id, "attrition": stack.predict_proba(ZT)[:, 1]}).to_csv(out, index=False)
print("saved", len(T))
