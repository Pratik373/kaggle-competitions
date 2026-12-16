import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

warnings.filterwarnings("ignore")
d, out = Path(sys.argv[1]), Path(sys.argv[2])
train, test = pd.read_csv(d / "train.csv"), pd.read_csv(d / "test.csv")
y = (train.attrition == "Yes").astype(int).to_numpy()
X = train.drop(columns=["id", "attrition"])
T = test.drop(columns=["id"])
cats = X.select_dtypes("object").columns.tolist()
nums = [c for c in X.columns if c not in cats]
for c in cats:
    dt = pd.CategoricalDtype(sorted(set(X[c]) | set(T[c])))
    X[c], T[c] = X[c].astype(dt), T[c].astype(dt)

names = ["depth3", "target_encoded", "mlp"]
oof = {n: np.zeros(len(X)) for n in names}
pred = {n: np.zeros(len(T)) for n in names}


def fit_lgb(name, a, ya, b, yb, c, va, **kw):
    m = lgb.LGBMClassifier(n_estimators=10000, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
                           random_state=42, verbosity=-1, **kw)
    m.fit(a, ya, eval_set=[(b, yb)], eval_metric="auc", callbacks=[lgb.early_stopping(150, verbose=False)])
    oof[name][va] = m.predict_proba(b)[:, 1]
    pred[name] += m.predict_proba(c)[:, 1] / 5


for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
    t = time.time()
    a, b = X.iloc[tr], X.iloc[va]
    fit_lgb("depth3", a, y[tr], b, y[va], T, va, max_depth=3, num_leaves=8, learning_rate=0.05)

    te = TargetEncoder(random_state=42)
    ea = te.fit_transform(a.astype(str), y[tr])
    add = [c + "_te" for c in X.columns]
    with_te = lambda x, e: pd.concat([x.reset_index(drop=True), pd.DataFrame(e, columns=add)], axis=1)
    fit_lgb("target_encoded", with_te(a, ea), y[tr], with_te(b, te.transform(b.astype(str))), y[va],
            with_te(T, te.transform(T.astype(str))), va, num_leaves=15, min_child_samples=200, learning_rate=0.03)

    prep = make_column_transformer((OneHotEncoder(sparse_output=False), cats), (StandardScaler(), nums))
    ma, mb, mt = (prep.fit_transform(a).astype("float32"), prep.transform(b).astype("float32"),
                  prep.transform(T).astype("float32"))
    nn = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=2048, learning_rate_init=2e-3,
                       early_stopping=True, validation_fraction=0.05, n_iter_no_change=5, max_iter=60,
                       random_state=42)
    nn.fit(ma, y[tr])
    oof["mlp"][va] = nn.predict_proba(mb)[:, 1]
    pred["mlp"] += nn.predict_proba(mt)[:, 1] / 5

    print(f"fold {fold}: " + " ".join(f"{n}={roc_auc_score(y[va], oof[n][va]):.5f}" for n in names)
          + f" ({time.time()-t:.0f}s)", flush=True)

for n in names:
    print(f"{n}: {roc_auc_score(y, oof[n]):.5f}")

logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
Z = np.column_stack([logit(oof[n]) for n in names])
ZT = np.column_stack([logit(pred[n]) for n in names])
print(f"equal blend: {roc_auc_score(y, Z.mean(axis=1)):.5f}")
stack = LogisticRegression().fit(Z, y)
print(f"stacked blend: {roc_auc_score(y, stack.decision_function(Z)):.5f} weights={stack.coef_.round(3).tolist()}")
sub = pd.DataFrame({"id": test.id, "attrition": stack.predict_proba(ZT)[:, 1]})
sub.to_csv(out, index=False)
print("saved", len(sub))
