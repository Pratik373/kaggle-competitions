"""Titanic: feature engineering + repeated stratified CV over a few models.

Usage: python scripts/titanic.py <data_dir> <submission.csv>
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

TITLE_MAP = {
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare",
    "Don": "Rare", "Dr": "Rare", "Major": "Rare", "Rev": "Rare",
    "Sir": "Rare", "Jonkheer": "Rare", "Dona": "Rare",
}


def features(train, test):
    df = pd.concat([train.drop(columns="Survived"), test], ignore_index=True)
    df["Title"] = (df.Name.str.extract(r",\s*([^\.]+)\.", expand=False)
                   .str.strip().replace(TITLE_MAP))
    df["FamilySize"] = df.SibSp + df.Parch + 1
    df["IsAlone"] = (df.FamilySize == 1).astype(int)
    df["HasCabin"] = df.Cabin.notna().astype(int)
    df["Deck"] = df.Cabin.str[0].fillna("U")
    df["TicketGroup"] = df.groupby("Ticket").Ticket.transform("count")
    df["Embarked"] = df.Embarked.fillna(df.Embarked.mode()[0])
    df["Fare"] = df.Fare.fillna(df.groupby("Pclass").Fare.transform("median"))
    df["FarePerPerson"] = df.Fare / df.TicketGroup
    # Age: median by Title and Pclass, which is a strong proxy for age
    df["Age"] = df.Age.fillna(df.groupby(["Title", "Pclass"]).Age.transform("median"))
    df["Age"] = df.Age.fillna(df.Age.median())
    df["Sex"] = (df.Sex == "female").astype(int)
    cols = ["Pclass", "Sex", "Age", "FamilySize", "IsAlone", "HasCabin",
            "TicketGroup", "FarePerPerson", "Title", "Embarked", "Deck"]
    X = pd.get_dummies(df[cols], columns=["Title", "Embarked", "Deck"], dtype=float)
    n = len(train)
    return X.iloc[:n], X.iloc[n:]


def main(data_dir, out_path):
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    y = train.Survived.values
    X, X_test = features(train, test)

    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
        "rf": RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                                     max_features="sqrt", random_state=0, n_jobs=-1),
        "gbm": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                          max_depth=3, subsample=0.8, random_state=0),
    }
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    for name, m in models.items():
        s = cross_val_score(m, X, y, cv=cv, scoring="accuracy")
        print(f"{name:7s} CV accuracy {s.mean():.4f} +/- {s.std():.4f}")

    # Soft-voting blend of all three
    def blend_proba(Xtr, ytr, Xte):
        return np.mean([m.fit(Xtr, ytr).predict_proba(Xte)[:, 1] for m in models.values()], axis=0)

    scores = []
    for tr, va in cv.split(X, y):
        p = blend_proba(X.iloc[tr], y[tr], X.iloc[va])
        scores.append(((p > 0.5).astype(int) == y[va]).mean())
    print(f"blend   CV accuracy {np.mean(scores):.4f} +/- {np.std(scores):.4f}")

    pred = (blend_proba(X, y, X_test) > 0.5).astype(int)
    pd.DataFrame({"PassengerId": test.PassengerId, "Survived": pred}).to_csv(out_path, index=False)
    print(f"wrote {out_path}: {len(pred)} rows, survival rate {pred.mean():.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
