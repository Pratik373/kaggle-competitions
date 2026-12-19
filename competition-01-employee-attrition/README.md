# Competition 01: Predicting Employee Attrition

[Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12): predict the probability that an employee leaves. Scored on ROC AUC.

## Files

- `attrition.ipynb`: exploration, LightGBM baseline and blend
- `scripts/screen.py`: one-fold comparison of ideas
- `scripts/cv.py`: 5-fold blend of two LightGBM models and a neural network
- `scripts/boost.py`: LightGBM, XGBoost and CatBoost blend
- `scripts/features.py`, `scripts/cv_v3.py`, `scripts/stack.py`: v3 pipeline (`python scripts/cv_v3.py . lgb4_glm xgb3_glm lgb4_raw cat4`, then `python scripts/stack.py . submission_v3.csv`)
- `scripts/screen_v3.py`: one-fold check of the v3 ideas
- `scripts/realmlp.py`: RealMLP neural network on the GPU
- `scripts/average_seeds.py`: averages each model's seeds before stacking (`python scripts/cv_v3.py . --seed 7 --gpu lgb4_glm xgb3_glm lgb4_raw cat4`, then `python scripts/average_seeds.py . lgb4_glm xgb3_glm lgb4_raw cat4`)

## Results

| Model | 5-fold CV AUC | Public score |
|-------|---------------|--------------|
| LightGBM baseline | 0.83552 | |
| Stacked blend (LightGBM x2 + neural network), Submission 1 | 0.83638 | 0.83771 |
| XGBoost | 0.83598 | |
| CatBoost | 0.83598 | |
| Stacked blend (LightGBM x2 + XGBoost + CatBoost), Submission 2 | 0.83650 | 0.83775 |
| v3: 4-leaf LightGBM and depth-3 XGBoost with per-value target encoding, counts, burnout and work-life residuals and a logistic-regression start, plus 4-leaf LightGBM and CatBoost, Submission 3 | 0.83666 | 0.83785 |
| RealMLP neural network (GPU), not used: stack weight about zero | 0.83320 | |
| v4: the v3 stack with each model averaged over 3 seeds (42, 7, 2026), Submission 4 | 0.83667 | pending |

XGBoost and CatBoost are about as good as LightGBM here, and blending them in adds only about 0.0001.

## Leaderboard

Public score 0.83771, rank 970 at the time of the screenshot (the rank shifts as others submit).

![Employee attrition leaderboard](leaderboard.png)

## Run it

Download the data from the competition page into this folder (it is not included here), then:

```
pip install pandas numpy scikit-learn matplotlib seaborn lightgbm xgboost catboost jupyter
jupyter notebook attrition.ipynb
python scripts/boost.py . submission_v2.csv
```
