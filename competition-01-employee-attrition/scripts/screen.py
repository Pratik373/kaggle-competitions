import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, TargetEncoder

d = Path(sys.argv[1])
train = pd.read_csv(d / "train.csv")
y = (train.attrition == "Yes").astype(int)
base = train.drop(columns=["id", "attrition"])
cats = base.select_dtypes("object").columns.tolist()
nums = [c for c in base.columns if c not in cats]
for c in cats:
    base[c] = base[c].astype("category")
tr, va = next(StratifiedKFold(5, shuffle=True, random_state=42).split(base, y))


def engineer(x):
    x = x.copy()
    x["income_per_level"] = x.monthly_income / x.job_level
    x["income_vs_role"] = x.monthly_income / x.groupby("job_role", observed=True).monthly_income.transform("mean")
    x["company_share"] = x.years_at_company / (x.total_working_years + 1)
    x["promo_share"] = x.years_since_promotion / (x.years_at_company + 1)
    x["years_per_company"] = x.total_working_years / (x.num_prior_companies + 1)
    x["career_start_age"] = x.age - x.total_working_years
    x["burnout_minus_engagement"] = x.burnout_score - x.engagement_score
    x["support_mean"] = x[["manager_support_score", "engagement_score", "work_life_balance_score"]].mean(axis=1)
    x["load"] = x.overtime_hours_per_week * 4 + x.commute_minutes / 3 + x.business_travel_days_per_year
    return x


def lgbm(x, name, **kw):
    t = time.time()
    p = dict(n_estimators=10000, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, random_state=42, verbosity=-1)
    p.update(kw)
    m = lgb.LGBMClassifier(**p)
    m.fit(x.iloc[tr], y.iloc[tr], eval_set=[(x.iloc[va], y.iloc[va])], eval_metric="auc",
          callbacks=[lgb.early_stopping(150, verbose=False)])
    pred = m.predict_proba(x.iloc[va])[:, 1]
    print(f"{name}: {roc_auc_score(y.iloc[va], pred):.5f} trees={m.best_iteration_} {time.time()-t:.0f}s", flush=True)
    return pred


fe = engineer(base)
lgbm(base, "baseline")
lgbm(fe, "engineered")
lgbm(base, "leaves7", num_leaves=7, min_child_samples=200)
lgbm(base, "leaves15_reg", num_leaves=15, min_child_samples=200, reg_lambda=5, colsample_bytree=0.6)
lgbm(base, "depth3", max_depth=3, num_leaves=8, colsample_bytree=0.6, learning_rate=0.05)
lgbm(base, "leaves63", num_leaves=63, min_child_samples=500, reg_lambda=10, colsample_bytree=0.6)

# Every column as a category, encoded by the target rate (cross-fitted inside the training fold)
te = TargetEncoder(random_state=42)
a = te.fit_transform(base.iloc[tr].astype(str), y.iloc[tr])
b = te.transform(base.iloc[va].astype(str))
x_te = base.copy()
for i, c in enumerate(base.columns):
    col = np.empty(len(base))
    col[tr], col[va] = a[:, i], b[:, i]
    x_te[c + "_te"] = col
lgbm(x_te, "target_encoded", num_leaves=15, min_child_samples=200, colsample_bytree=0.6)

# Smooth additive logistic regression
lr = make_pipeline(
    make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), cats),
        (SplineTransformer(n_knots=8, degree=3), nums)),
    LogisticRegression(C=1.0, max_iter=2000))
lr.fit(base.iloc[tr], y.iloc[tr])
print(f"spline_logistic: {roc_auc_score(y.iloc[va], lr.predict_proba(base.iloc[va])[:, 1]):.5f}", flush=True)
