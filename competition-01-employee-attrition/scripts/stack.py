"""Stack the saved predictions in preds/ with a logistic regression.

Usage: python scripts/stack.py <data_dir> <output_csv> [<model> ...]   (default: every model in preds/)
The stack score is itself cross-validated, so it is not inflated by fitting the weights on the same rows.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

d, out = Path(sys.argv[1]), Path(sys.argv[2])
names = sys.argv[3:] or sorted(p.stem[4:] for p in (d / "preds").glob("oof_*.npy"))
y = (pd.read_csv(d / "train.csv", usecols=["attrition"]).attrition == "Yes").astype(int).to_numpy()
test_id = pd.read_csv(d / "test.csv", usecols=["id"]).id
Z = np.column_stack([np.load(d / "preds" / f"oof_{n}.npy") for n in names])
ZT = np.column_stack([np.load(d / "preds" / f"test_{n}.npy") for n in names])

for n, col in zip(names, Z.T):
    print(f"{n}: {roc_auc_score(y, col):.5f}")
print(f"equal blend: {roc_auc_score(y, Z.mean(axis=1)):.5f}")
stack = LogisticRegression(C=1.0)
cv = cross_val_predict(stack, Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=7), method="decision_function")
stack.fit(Z, y)
print(f"stacked blend (cross-validated): {roc_auc_score(y, cv):.5f}")
print("weights:", dict(zip(names, stack.coef_[0].round(3))))
pd.DataFrame({"id": test_id, "attrition": stack.predict_proba(ZT)[:, 1]}).to_csv(out, index=False)
print("saved", out)
