# Competition 02: Titanic

[Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic): predict which passengers survived. Scored on accuracy.

## Files

- `titanic.ipynb`: the main notebook. Data exploration, baseline, feature engineering, group-survival feature, cross-validation and the final submission, with explanations throughout
- `scripts/titanic.py`: first attempt (many features, three-model blend)

## Results

| Attempt | CV accuracy | Public score |
|---------|-------------|--------------|
| 1. Three-model blend, many features (`scripts/titanic.py`) | 0.8364 | 0.76315 |
| 2. Logistic regression + random forest with ticket/surname group-survival features (`titanic.ipynb`) | 0.8384 | 0.79186 |
| 3. Attempt 2 plus survival of the other women and children in the same ticket / surname+fare group (`titanic.ipynb`, section 8) | 0.8432 | 0.79425 |

Attempt 1 scored below the "women survive" rule (about 0.766) even though its CV looked good, so attempt 2 uses fewer features, simpler models and a leak-free group-survival feature. The test set is smaller and harder than the training data, so CV overstates the leaderboard score by a couple of points.

## Leaderboard

Best public score 0.79425, rank 1558 at the time of the screenshot (the rank shifts as others submit).

![Titanic leaderboard](leaderboard.png)

## Run it

Download the data from the competition page into this folder (it is not included here), then:

```
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook titanic.ipynb
```
