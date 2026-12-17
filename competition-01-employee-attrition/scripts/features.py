"""Shared feature building for the v3 pipeline.

Ideas from the competition discussion:
- every column's values carry signal on their own (a "staircase"), so each column is
  also target-encoded as a category, fitted inside the training fold only
- how common each value is (log count) helps the encodings
- burnout and work-life balance follow near-linear formulas; the part each formula
  does not explain (the residual) is a useful feature
- a logistic regression on the encodings gives the trees a starting point (GLM start)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, TargetEncoder

TARGET, ID = "attrition", "id"


def load(data_dir):
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    y = (train[TARGET] == "Yes").astype(int).to_numpy()
    return train.drop(columns=[TARGET]), test, y


def base_features(train, test):
    """Features that never look at the target, built on train and test together."""
    full = pd.concat([train, test], ignore_index=True).drop(columns=[ID])
    cols = list(full.columns)
    cats = full.select_dtypes(["object", "bool"]).columns.tolist()

    onsite = (full.work_mode == "Onsite").astype(float)
    remote = (full.work_mode == "Remote").astype(float)
    b_x = np.column_stack([full.overtime_hours_per_week, full.manager_support_score, full.commute_minutes,
                           full.perceived_ai_job_risk, onsite, remote])
    w_x = np.column_stack([full.overtime_hours_per_week, full.burnout_score, full.commute_minutes])
    extra = pd.DataFrame({
        "burnout_resid": full.burnout_score - LinearRegression().fit(b_x, full.burnout_score).predict(b_x),
        "wlb_resid": full.work_life_balance_score - LinearRegression().fit(w_x, full.work_life_balance_score).predict(w_x),
    })
    for c in cols:
        extra[c + "_logcnt"] = np.log1p(full[c].map(full[c].value_counts()))

    raw = full.copy()
    for c in cats:
        raw[c] = raw[c].astype(str).astype("category")
    keys = full.astype(str)  # every column as a category, for per-value encoding
    n = len(train)
    split = lambda df: (df.iloc[:n].reset_index(drop=True), df.iloc[n:].reset_index(drop=True))
    return split(raw), split(extra), split(keys), cols


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def target_encode(k_tr, y_tr, k_others, seed=42):
    """Per-value target encoding: cross-fitted on the training rows, plain fit for the rest."""
    te = TargetEncoder(target_type="binary", random_state=seed)
    names = [c + "_te" for c in k_tr.columns]
    a = pd.DataFrame(logit(te.fit_transform(k_tr, y_tr)), columns=names)
    others = [pd.DataFrame(logit(te.transform(k)), columns=names) for k in k_others]
    return a, others


def glm_start(f_tr, y_tr, f_others, seed=42):
    """Cross-fitted logistic regression logit, used as the trees' starting score."""
    def fit(a, ya):
        sc = StandardScaler().fit(a)
        return sc, LogisticRegression(C=0.1, max_iter=1000).fit(sc.transform(a), ya)

    init_tr = np.zeros(len(f_tr))
    for itr, iva in StratifiedKFold(5, shuffle=True, random_state=seed).split(f_tr, y_tr):
        sc, m = fit(f_tr.iloc[itr], y_tr[itr])
        init_tr[iva] = m.decision_function(sc.transform(f_tr.iloc[iva]))
    sc, m = fit(f_tr, y_tr)
    return init_tr, [m.decision_function(sc.transform(f)) for f in f_others]
